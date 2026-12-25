#!/usr/bin/env bash
set -euo pipefail

source_url="${1:-}"
if [[ -n "$source_url" ]]; then
  source_url="${source_url%/}"
  bundle_dir="${DEPLOYMENT_DIR:-$PWD/sms-lan-deployment}"
  mkdir -p "$bundle_dir"
  archive_path="$(mktemp)"
  trap 'rm -f "$archive_path"' EXIT
  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to fetch deployment files from the LAN server." >&2
    exit 1
  fi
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

registry_host="$(sed -n 's/^REGISTRY_HOST=//p' "$bundle_dir/.env" | head -n 1)"
if [[ -z "$registry_host" ]]; then
  echo "REGISTRY_HOST is missing from $bundle_dir/.env." >&2
  exit 1
fi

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

echo "API:        http://localhost:8000"
echo "Prometheus: http://localhost:9090"
echo "Grafana:    http://localhost:3000"
