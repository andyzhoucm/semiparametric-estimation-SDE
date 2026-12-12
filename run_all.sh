#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
mode=${1:-all}
if (( $# )); then shift; fi
case "$mode" in
 smoke) export DEVICE=${DEVICE:-cpu}; default=smoke ;;
 all|sde|hvac) export DEVICE=${DEVICE:-cuda}; default=formal ;;
 plan) exec python experiments/suite.py /dev/null --plan "$@" ;;
 *) echo 'usage: bash run_all.sh [all|sde|hvac|smoke|plan] [--groups ...] [--reps 1..100]' >&2; exit 2 ;;
esac
out=${OUT:-"$PWD/results/$default"}
mkdir -p "$out"
exec 9>"$out/pipeline.lock"
flock -n 9 || { echo "Output directory already in use" >&2; exit 1; }
python experiments/pipeline.py "$out" "$mode" "$@" 2>&1 | tee -a "$out/pipeline.log"
