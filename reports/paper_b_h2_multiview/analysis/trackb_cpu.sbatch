#!/usr/bin/env bash
#SBATCH --partition=cpu-c3
#SBATCH --exclude=c4,g1,g2,g3,g4
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:30:00
set -euo pipefail
base=/mnt/S1/sdata/workbench/Virtual_Cell/gssong
root="$base/paper_b_h2_posthoc"
vc="$base/vc_build_v1"
code="$base/followup_20261124/h2_e5_upgrade/code/d9900bc"
[[ "${SLURM_JOB_NAME:-}" == paper-b-* && "$SLURM_CPUS_PER_TASK" -le 8 ]]
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/analysis:$code/src:$base/followup_20261124/h2_e1e3/deps:$base/nextgen_v2/h2_v2/deps:$vc/v0plus-runs/lincs-pathway-e382c8a-hdf/dependencies/wheel:$vc/v0plus-model-deps:$vc/function/prepare-deps:$base/vcell_liver/vcell_r12_runtime_cu126"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp" MPLCONFIGDIR="$root/cache/matplotlib"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
exec "$base/nextgen_5track/runtime/bin/python" "$root/analysis/$1"
