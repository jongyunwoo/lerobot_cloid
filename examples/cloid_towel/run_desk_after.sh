#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${CLOID_PYTHON:-$HOME/anaconda3/envs/clothdojo/bin/python}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=osmesa WARP_CACHE_PATH="$PWD/outputs/cloid_warp_desk"
OUT=outputs/cloid_towel_expert/desk_v3_seed48_1000
mkdir -p "$OUT"
case "${1:-status}" in
    status) exec "$PY" examples/cloid_towel/desk_queue.py status ;;
    wait|run) exec "$PY" examples/cloid_towel/desk_queue.py "$1" >> "$OUT/run.log" 2>&1 ;;
    *) echo "Usage: bash examples/cloid_towel/run_desk_after.sh status|wait|run" >&2; exit 2 ;;
esac
