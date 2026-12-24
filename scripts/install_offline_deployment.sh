#!/usr/bin/env bash
set -euo pipefail

bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
compose_file="$bundle_dir/docker-compose.yml"
images_file="$bundle_dir/docker-images.tar"
model_bundle="$bundle_dir/models/sms-model.zip"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required on the offline machine." >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required on the offline machine." >&2
  exit 1
fi
if [[ ! -f "$images_file" || ! -f "$model_bundle" || ! -f "$compose_file" ]]; then
  echo "Offline package is incomplete: expected docker-images.tar, models/sms-model.zip, and docker-compose.yml." >&2
  exit 1
fi

echo "Loading API, Prometheus, and Grafana images"
docker load -i "$images_file"

mkdir -p "$bundle_dir/models" "$bundle_dir/logs" "$bundle_dir/reports"

echo "Verifying and installing the model"
docker compose -f "$compose_file" run --rm --no-deps api \
  python -m spam_detection.model_transfer install \
  --bundle /app/models/sms-model.zip \
  --destination /app/models/model.joblib

echo "Starting API, Prometheus, and Grafana without pulling images"
docker compose -f "$compose_file" up -d --pull never
docker compose -f "$compose_file" ps

echo "API:        http://localhost:8000"
echo "Prometheus: http://localhost:9090"
echo "Grafana:    http://localhost:3000"
