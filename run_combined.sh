#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DEVICE=${DEVICE:-cuda} GPU_WORKERS=${GPU_WORKERS:-4} HVAC_WORKERS=${HVAC_WORKERS:-2}
exec python -u followup/combined.py "$@"
