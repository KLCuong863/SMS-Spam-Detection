#!/usr/bin/env bash
set -euo pipefail

registry_name="sms-lan-registry"
registry_port="${REGISTRY_PORT:-5000}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required on the registry machine." >&2
  exit 1
fi

if docker container inspect "$registry_name" >/dev/null 2>&1; then
  docker start "$registry_name" >/dev/null
else
  docker run -d --restart unless-stopped --name "$registry_name" \
    -p "0.0.0.0:${registry_port}:5000" \
    -v sms-lan-registry-data:/var/lib/registry registry:2
fi

echo "Registry is listening on port $registry_port."
echo "Find this machine's LAN IP and set REGISTRY_HOST=<LAN-IP>:$registry_port."
