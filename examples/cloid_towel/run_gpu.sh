#!/usr/bin/env bash
# Run from the clothdojo conda environment. No real robot or CPU dynamics.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${CONDA_PREFIX:?Activate the clothdojo conda environment first}/bin/python"
EX=examples/cloid_towel
MODE=${1:-check}
collection_dir=
usage() {
    echo "Usage: bash $EX/run_gpu.sh check|pilot|full|sequence [attempts]|successes target max_attempts|collect1000" >&2
    exit 2
}
case "$MODE" in
    collect1000)
        (( $# == 1 )) || usage
        # One reproducible, resumable collection. Keep the calibration runs separate.
        MODE=successes
        set -- successes 1000 1500
        SEED=47
        COMPENSATE=1
        RENDER=0
        EAGER=0
        collection_dir=outputs/cloid_towel_expert/sequence_v3_seed47_1000
        echo "Episode 6 v3, seed $SEED, CUDA only, target $2 successes in at most $3 attempts"
        ;;
    check|pilot|full) (( $# <= 1 )) || usage ;;
    sequence) (( $# == 1 )) || { (( $# == 2 )) && [[ $2 =~ ^[1-9][0-9]*$ ]]; } || usage ;;
    successes) (( $# == 3 )) && [[ $2 =~ ^[1-9][0-9]*$ && $3 =~ ^[1-9][0-9]*$ ]] && (( $2 <= $3 )) || usage ;;
    *) usage ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export WARP_CACHE_PATH="$PWD/outputs/cloid_warp"
"$PY" - <<'PY'
from pathlib import Path
import sys
import warp as wp
from clothdojo.assets.materials import load_material_catalog, require_polyhaven_assets
print("Python",sys.executable)
if sys.platform.startswith("linux"):
    print("NVIDIA devices:", [p.name for p in sorted(Path("/dev").glob("nvidia*"))])
wp.init()
if not wp.is_cuda_available():
    if sys.platform.startswith("linux") and not Path("/dev/nvidiactl").exists():
        raise SystemExit("No /dev/nvidiactl in this process. Run in the GPU-enabled host terminal. No CPU fallback.")
    raise SystemExit("No CUDA device accessible. Both physics solvers require CUDA. No CPU fallback.")
print("GPU", wp.get_device("cuda:0").name)
print(require_polyhaven_assets(Path.home() / "clothdojo.github.io/data/visual-assets/polyhaven",load_material_catalog()))
PY
extra=()
if [[ -n $collection_dir ]]; then
    OUT=$collection_dir
    mkdir -p "$OUT"
    exec 9>"$OUT/.collect.lock"
    flock -n 9 || { echo "Collection already running at $OUT" >&2; exit 1; }
    if [[ -f "$OUT/generalize/collection.json" ]]; then
        extra+=(--resume)
    fi
elif [[ -n ${RESUME:-} ]]; then
    [[ $MODE == sequence || $MODE == successes ]] || usage
    OUT="$RESUME"
    [[ -f "$OUT/generalize/collection.json" ]] || { echo "Missing sequence collection at $OUT" >&2; exit 1; }
    extra+=(--resume)
else
    OUT="outputs/cloid_towel_expert/gpu_${MODE}_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$(dirname "$OUT")"
    mkdir "$OUT"
fi
echo "Output: $OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
if [[ ${EAGER:-0} == 1 ]]; then extra+=(--eager); fi
if [[ ${ADAPTIVE:-0} == 1 ]]; then extra+=(--adaptive); fi
if [[ ${COMPENSATE:-0} == 1 ]]; then extra+=(--compensate); fi
run_fold_batch() {
    local folder="$OUT/${4:-$1}"
    "$PY" "$EX/run_expert.py" --suite "$1" --seed "$2" --trials "$3" --output "$folder" --device cuda "${extra[@]}"
    "$PY" "$EX/verify_expert.py" "$folder"
}
if [[ $MODE == successes ]]; then
    extra+=(--sequence --successes "$2")
    run_fold_batch generalize "${SEED:-44}" "$3"
    if [[ -n $collection_dir ]]; then
        "$PY" - "$OUT/generalize" "$2" <<'PY'
import json
import sys
from pathlib import Path

root, target = Path(sys.argv[1]), int(sys.argv[2])
passed = json.loads((root / "stage_rates.json").read_text())["successful_traces"]
if len(set(passed)) != target or len(passed) != target:
    raise SystemExit(f"Target not met. Verified {len(passed)}/{target} successes. Results in {root}")
print(f"Verified all {target} successes in {root / 'stage_rates.json'}")
PY
    fi
elif [[ $MODE == sequence ]]; then
    extra+=(--sequence)
    # No count reuses the three calibration scenes. An explicit count uses
    # the same random stream as the 200 first-fold trials.
    default_seed=43
    if (( $# == 2 )); then default_seed=44; fi
    run_fold_batch generalize "${SEED:-$default_seed}" "${2:-${TRIALS:-3}}"
elif [[ $MODE == check || $MODE == pilot ]]; then
    run_fold_batch generalize 43 3
else
    run_fold_batch random 42 16
    run_fold_batch generalize 44 200
fi
# Keep all trials, including failed folds. Render the first three in index order.
if [[ ${RENDER:-1} == 1 ]]; then
    for trial in 000 001 002; do
        dir="$OUT/generalize/trial_$trial"
        [[ -d "$dir" ]] || break
        MUJOCO_GL=egl "$PY" "$EX/render.py" "$dir" --robot-view --clean --stride 1
    done
    if [[ $MODE != full && ! -d "$OUT/generalize/trial_003" ]]; then
        "$PY" "$EX/verify_expert.py" "$OUT/generalize" --manifest
    fi
fi
if [[ $MODE == pilot ]]; then
    run_fold_batch generalize 45 12 pilot_45
fi
echo "Results: $OUT"
