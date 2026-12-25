#!/usr/bin/env bash
set -euo pipefail

source_url="${1:-}"
if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required on the deployment machine." >&2
  exit 1
fi

if [[ -n "$source_url" ]]; then
  source_url="${source_url%/}"
  bundle_dir="${DEPLOYMENT_DIR:-$PWD/sms-lan-deployment}"
  mkdir -p "$bundle_dir"
  archive_path="$(mktemp)"
  trap 'rm -f "$archive_path"' EXIT
  echo "Downloading model and deployment configuration from $source_url"
  curl --fail --silent --show-error --location \
    "$source_url/deployment-assets.tar.gz" -o "$archive_path"
  tar -xzf "$archive_path" -C "$bundle_dir"
  rm -f "$archive_path"
  trap - EXIT
else
  bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi

compose_file="$bundle_dir/docker-compose.yml"
model_bundle="$bundle_dir/models/sms-model.zip"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required on the deployment machine." >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required on the deployment machine." >&2
  exit 1
fi
if [[ ! -f "$model_bundle" || ! -f "$compose_file" || ! -f "$bundle_dir/.env" ]]; then
  echo "Package incomplete: expected .env, docker-compose.yml, and models/sms-model.zip." >&2
  exit 1
fi

registry_host="$(sed -n 's/^REGISTRY_HOST=//p' "$bundle_dir/.env" | head -n 1 | tr -d '\r')"
api_port="${API_PORT:-$(sed -n 's/^API_PORT=//p' "$bundle_dir/.env" | head -n 1 | tr -d '\r')}"
prometheus_port="${PROMETHEUS_PORT:-$(sed -n 's/^PROMETHEUS_PORT=//p' "$bundle_dir/.env" | head -n 1 | tr -d '\r')}"
grafana_port="${GRAFANA_PORT:-$(sed -n 's/^GRAFANA_PORT=//p' "$bundle_dir/.env" | head -n 1 | tr -d '\r')}"
api_port="${api_port:-8000}"
prometheus_port="${prometheus_port:-19090}"
grafana_port="${grafana_port:-3000}"
if [[ -z "$registry_host" ]]; then
  echo "REGISTRY_HOST is missing from $bundle_dir/.env." >&2
  exit 1
fi
if [[ "$registry_host" == *://* || "$registry_host" == */* || ! "$registry_host" =~ ^[A-Za-z0-9.-]+(:[0-9]+)?$ ]]; then
  echo "REGISTRY_HOST must be a host name or IPv4 address, optionally followed by :port, without a URL scheme or path." >&2
  exit 1
fi

echo "Checking HTTP registry $registry_host"
curl --fail --silent --show-error --max-time 5 "http://$registry_host/v2/" -o /dev/null

echo "Pulling API, Prometheus, and Grafana images from HTTP registry $registry_host"
docker compose --project-directory "$bundle_dir" -f "$compose_file" pull

mkdir -p "$bundle_dir/models" "$bundle_dir/logs" "$bundle_dir/reports"

echo "Verifying and installing the model"
docker compose --project-directory "$bundle_dir" -f "$compose_file" run \
  --pull never --rm --no-deps api \
  python -m spam_detection.model_transfer install \
  --bundle /app/models/sms-model.zip \
  --destination /app/models/model.joblib

echo "Starting API, Prometheus, and Grafana without another registry request"
docker compose --project-directory "$bundle_dir" -f "$compose_file" up -d --pull never
docker compose --project-directory "$bundle_dir" -f "$compose_file" ps

wait_for_http() {
  local label="$1"
  local url="$2"
  local attempt

  for attempt in $(seq 1 45); do
    if curl --fail --silent --show-error --max-time 3 "$url" -o /dev/null 2>/dev/null; then
      echo "$label is ready: $url"
      return 0
    fi
    sleep 2
  done

  echo "$label did not become ready within 90 seconds: $url" >&2
  docker compose --project-directory "$bundle_dir" -f "$compose_file" ps >&2
  docker compose --project-directory "$bundle_dir" -f "$compose_file" logs --tail 40 >&2
  return 1
}

wait_for_http "API" "http://localhost:${api_port}/health"
wait_for_http "Prometheus" "http://localhost:${prometheus_port}/-/ready"
wait_for_http "Grafana" "http://localhost:${grafana_port}/api/health"

echo "API:        http://localhost:${api_port}"
echo "Prometheus: http://localhost:${prometheus_port}"
echo "Grafana:    http://localhost:${grafana_port}"
