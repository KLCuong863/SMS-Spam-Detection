#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${1:-$repo_root/dist/offline-deployment}"
output_dir="$(mkdir -p "$output_dir" && cd "$output_dir" && pwd)"

api_image="sms-spam-api:latest"
prometheus_image="prom/prometheus:v2.55.1"
grafana_image="grafana/grafana:11.3.0"

if [[ ! -f "$repo_root/models/model.joblib" ]]; then
  echo "Missing $repo_root/models/model.joblib; train or provide the production model first." >&2
  exit 1
fi

if [[ -n "${PYTHON:-}" ]]; then
  python_bin="$PYTHON"
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
  python_bin="$repo_root/.venv/bin/python"
else
  python_bin="python"
fi

cd "$repo_root"
echo "Building API image: $api_image"
docker compose build api

echo "Pulling monitoring images on the connected machine"
docker pull "$prometheus_image"
docker pull "$grafana_image"

echo "Saving all three images"
docker save -o "$output_dir/docker-images.tar" \
  "$api_image" "$prometheus_image" "$grafana_image"

mkdir -p "$output_dir/models" "$output_dir/monitoring"
"$python_bin" -m spam_detection.model_transfer export \
  --model "$repo_root/models/model.joblib" \
  --bundle "$output_dir/models/sms-model.zip"

cp "$repo_root/docker-compose.offline.yml" "$output_dir/docker-compose.yml"
cp -R "$repo_root/monitoring/." "$output_dir/monitoring/"
cp "$repo_root/scripts/install_offline_deployment.sh" "$output_dir/install.sh"
chmod +x "$output_dir/install.sh"

echo "Offline deployment package ready at: $output_dir"
echo "Transfer the entire directory using an approved internal channel."
