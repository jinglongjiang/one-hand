#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
source "$repo/scripts/common.sh"
exec "$P4_ENV/bin/python" -m p4.prototypes.action_exchange.run "$@"
