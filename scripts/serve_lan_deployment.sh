#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="${1:-$repo_root/dist/lan-deployment}"
port="${LAN_FILE_PORT:-8080}"

if [[ ! -f "$package_dir/install.sh" || ! -f "$package_dir/deployment-assets.tar.gz" ]]; then
  echo "Missing install.sh or deployment-assets.tar.gz in $package_dir. Run export_offline_deployment.sh first." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required to serve the deployment files on the LAN." >&2
  exit 1
fi

package_dir="$(cd "$package_dir" && pwd)"
echo "Serving $package_dir on port $port. Keep this process running while machine B installs."
python3 -m http.server "$port" --bind 0.0.0.0 --directory "$package_dir"
