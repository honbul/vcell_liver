#!/usr/bin/env bash
#SBATCH --partition=cpu-c3
#SBATCH --nodelist=c3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
base=/mnt/S1/sdata/workbench/Virtual_Cell/gssong
root="$base/followup_20261126/paper_b_v5_rebuttal"
h3="$base/nextgen_v2/h3_v2"
e1="$base/followup_20261124/h2_e1e3"
e4="$base/followup_20261124/h2_e4_loso"
e5="$base/followup_20261124/h2_e5_upgrade"
audit="$base/paper_b_h2_posthoc/analysis"
vc="$base/vc_build_v1"
export REBUTTAL_ROOT="$root" PYTHONDONTWRITEBYTECODE=1
code=${REBUTTAL_CODE:-"$root/code"}
h3_src="$h3/code/full-lincs-v32-capped/src"
if [[ "${1}" == exp04* ]]; then
    h3_src="$code/src"
fi
export PYTHONPATH="$code/rebuttal:$e1/code/score-release/src:$e5/code/d9900bc/src:$e4/code/3419cae/src:$audit/pins:$audit:$h3_src:$h3/deps:$e1/deps:$base/nextgen_v2/h2_v2/deps:$vc/v0plus-runs/lincs-pathway-e382c8a-hdf/dependencies/wheel:$vc/v0plus-model-deps:$vc/function/prepare-deps:$base/vcell_liver/vcell_r12_runtime_cu126"
if [[ "${REBUTTAL_ARCHIVED_NUMERIC_STACK:-0}" == 1 ]]; then
    # Keep the commissioned interpreter and load the original CPU kernel libraries.
    export PYTHONPATH="$PYTHONPATH:$base/vcell_liver_r11_chemical_probe/assets/study-env/lib/python3.10/site-packages"
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="$root/tmp/${SLURM_JOB_ID}" XDG_CACHE_HOME="$root/cache" MPLCONFIGDIR="$root/cache/matplotlib"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
cd "$root"
exec /usr/bin/time -f "REBUTTAL_USAGE elapsed=%e rss_kb=%M exit=%x" "$base/nextgen_5track/runtime/bin/python" "$code/rebuttal/$1.py" "${@:2}"
