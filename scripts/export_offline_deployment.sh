#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${1:-$repo_root/dist/lan-deployment}"
registry_host="${REGISTRY_HOST:-}"
platforms="linux/amd64,linux/arm64"

if [[ -z "$registry_host" ]]; then
  echo "Set REGISTRY_HOST to the LAN registry host and port, for example 192.168.1.20:1111." >&2
  exit 1
fi
if [[ "$registry_host" == *://* || "$registry_host" == */* ]]; then
  echo "REGISTRY_HOST must be host:port only, without http:// or a path." >&2
  exit 1
fi
if [[ ! "$registry_host" =~ ^[A-Za-z0-9.-]+(:[0-9]+)?$ ]]; then
  echo "REGISTRY_HOST must be a DNS name or IPv4 address, optionally followed by :port." >&2
  exit 1
fi
if [[ ! -f "$repo_root/models/model.joblib" ]]; then
  echo "Missing $repo_root/models/model.joblib; train or provide the production model first." >&2
  exit 1
fi

output_dir="$(mkdir -p "$output_dir" && cd "$output_dir" && pwd)"
api_image="$registry_host/sms-spam-api:latest"
prometheus_image="$registry_host/sms-prometheus:v2.55.1"
grafana_image="$registry_host/sms-grafana:11.3.0"

if [[ -n "${PYTHON:-}" ]]; then
  python_bin="$PYTHON"
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
  python_bin="$repo_root/.venv/bin/python"
else
  python_bin="python"
fi

if ! docker buildx version >/dev/null 2>&1; then
  echo "Docker Buildx is required to publish multi-platform images." >&2
  exit 1
fi

cd "$repo_root"
buildkit_config="$(mktemp)"
trap 'rm -f "$buildkit_config"' EXIT
cat >"$buildkit_config" <<EOF
[registry."$registry_host"]
  http = true
EOF

builder_name="sms-lan-registry-$(printf '%s' "$registry_host" | tr '.:/_' '----')"
if ! docker buildx inspect "$builder_name" >/dev/null 2>&1; then
  docker buildx create --name "$builder_name" --driver docker-container \
    --buildkitd-config "$buildkit_config" --use
fi
docker buildx use "$builder_name"
docker buildx inspect --bootstrap >/dev/null

echo "Building and publishing API image for: $platforms"
docker buildx build --platform "$platforms" --tag "$api_image" --push "$repo_root"

publish_platform_image() {
  local source_image="$1"
  local target_image="$2"
  local platform="$3"
  local suffix="${platform##*/}"
  local platform_tag="${target_image}-${suffix}"

  echo "Mirroring $source_image for $platform" >&2
  docker pull --platform "$platform" "$source_image" >&2
  docker tag "$source_image" "$platform_tag" >&2
  docker push "$platform_tag" >&2
  printf '%s\n' "$platform_tag"
}

publish_manifest() {
  local source_image="$1"
  local target_image="$2"
  local platform_tags=()
  local platform

  IFS=',' read -r -a requested_platforms <<< "$platforms"
  for platform in "${requested_platforms[@]}"; do
    platform="${platform//[[:space:]]/}"
    platform_tags+=("$(publish_platform_image "$source_image" "$target_image" "$platform")")
  done
  docker buildx imagetools create --tag "$target_image" "${platform_tags[@]}"
}

publish_manifest "prom/prometheus:v2.55.1" "$prometheus_image"
publish_manifest "grafana/grafana:11.3.0" "$grafana_image"

mkdir -p "$output_dir/models" "$output_dir/monitoring"
"$python_bin" -m spam_detection.model_transfer export \
  --model "$repo_root/models/model.joblib" \
  --bundle "$output_dir/models/sms-model.zip"

cp "$repo_root/docker-compose.offline.yml" "$output_dir/docker-compose.yml"
cp -R "$repo_root/monitoring/." "$output_dir/monitoring/"
cp "$repo_root/scripts/install_offline_deployment.sh" "$output_dir/install.sh"
chmod +x "$output_dir/install.sh"
cat >"$output_dir/.env" <<EOF
REGISTRY_HOST=$registry_host
API_PORT=${API_PORT:-8000}
PROMETHEUS_PORT=${PROMETHEUS_PORT:-19090}
GRAFANA_PORT=${GRAFANA_PORT:-3000}
EOF
tar -czf "$output_dir/deployment-assets.tar.gz" -C "$output_dir" \
  .env docker-compose.yml models/sms-model.zip monitoring

echo "LAN deployment package ready at: $output_dir"
if command -v sha256sum >/dev/null 2>&1; then
  echo "Out-of-band SHA-256 verification checksums:"
  (cd "$output_dir" && sha256sum install.sh deployment-assets.tar.gz models/sms-model.zip)
fi
echo "Start scripts/serve_lan_deployment.sh on this machine so the deployment machine can fetch install.sh and deployment-assets.tar.gz."
