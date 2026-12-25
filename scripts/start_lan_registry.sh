#!/usr/bin/env bash
set -euo pipefail

registry_name="sms-lan-registry"
registry_port="${REGISTRY_PORT:-1111}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required on the registry machine." >&2
  exit 1
fi

start_registry() {
  docker run -d --restart unless-stopped --name "$registry_name" \
    -p "0.0.0.0:${registry_port}:5000" \
    -v sms-lan-registry-data:/var/lib/registry registry:2 >/dev/null
}

if docker container inspect "$registry_name" >/dev/null 2>&1; then
  current_binding="$(docker port "$registry_name" 5000/tcp 2>/dev/null || true)"
  if [[ "$current_binding" != *":${registry_port}" ]]; then
    echo "Recreating registry container for host port $registry_port; registry data volume is preserved."
    docker rm -f "$registry_name" >/dev/null
    start_registry
  else
    docker start "$registry_name" >/dev/null
  fi
else
  start_registry
fi

echo "Registry is listening on port $registry_port."
echo "Find this machine's LAN IP and set REGISTRY_HOST=<LAN-IP>:$registry_port."
