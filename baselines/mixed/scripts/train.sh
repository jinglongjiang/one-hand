#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
exec "$P4_ENV/bin/python" -m p4.run train "$@"
