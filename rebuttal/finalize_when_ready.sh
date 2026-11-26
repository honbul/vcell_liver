#!/usr/bin/env bash
set -euo pipefail

base=/mnt/S1/sdata/workbench/Virtual_Cell/gssong
run="$base/followup_20261126/paper_b_v5_rebuttal"
checkout=$(git rev-parse --show-toplevel)
test "$(git -C "$checkout" branch --show-current)" = research/paper-b-v5-rebuttal-experiments
test -z "$(git -C "$checkout" status --porcelain)"

wait_until_ready() {
    ssh -o BatchMode=yes -o ConnectTimeout=12 g1 bash -s -- "$run" <<'REMOTE'
set -euo pipefail
r=$1
ready=1
for receipt in exp01_e3_hier_mtk/e3_hier_mtk_selection_receipt.json \
    exp02_held68_native/exp02_receipt.json \
    exp03_crossscreen_symmetry_and_nested/exp03_score_receipt.json \
    exp04_h3v2_parts_fix/parts_fix_core_score_receipt.json \
    exp04_h3v2_parts_fix/parts_fix_native_score_receipt.json \
    exp04_h3v2_parts_fix/parts_fix_nonheld_score_receipt.json; do
    if [[ ! -s "$r/$receipt" ]]; then ready=0; fi
done
queue=$(squeue -h -u gssong -o '%j')
if grep -q '^pb6-' <<< "$queue"; then
    printf 'RUNNING\n'
elif (( ready )); then
    printf 'READY\n'
else
    printf 'INCOMPLETE\n'
fi
REMOTE
}
while true; do
    state=$(wait_until_ready) || state=RETRY
    case "$state" in
        READY) break ;;
        INCOMPLETE) printf 'Slurm is terminal and required receipts are missing.\n' >&2; exit 2 ;;
        RUNNING|RETRY) sleep 45 ;;
        *) printf 'Unexpected readiness response %s\n' "$state" >&2; exit 1 ;;
    esac
done

code_commit=$(git -C "$checkout" rev-parse HEAD)
worktrees=(followup_h2_e1e3 followup_h2_e4_loso followup_h2_e5_upgrade nextgen_h3_v2)
for label in "${worktrees[@]}"; do
    path="$(dirname "$checkout")/$label"
    test -z "$(git -C "$path" status --porcelain)"
    printf '%s\t%s\tclean\n' "$label" "$(git -C "$path" rev-parse HEAD)"
done | ssh g1 "cat > '$run/integrity/worktrees.after.tsv'"

ssh g1 bash -s -- "$base" "$run" "$code_commit" <<'REMOTE'
set -euo pipefail
base=$1
r=$2
code_commit=$3
[[ "$code_commit" =~ ^[a-f0-9]{40}$ ]]
cd "$base"
touch "$r/integrity/stop_slurm_observation"
find followup_20261124/{h2_e1e3,h2_e4_loso,h2_e5_upgrade} nextgen_v2/h3_v2 paper_b_h2_posthoc/tables \
    -type f -printf '%p\t%s\t%T@\t%C@\n' | LC_ALL=C sort > "$r/integrity/archives.after.tsv"
cmp "$r/integrity/archives.before.tsv" "$r/integrity/archives.after.tsv"
cmp "$r/integrity/worktrees.before.tsv" "$r/integrity/worktrees.after.tsv"
watcher=$(cat "$r/integrity/slurm_observation.pid")
while ps -p "$watcher" -o args= | grep -q '[w]atch_slurm.py'; do sleep 2; done
if [[ ! -d "$r/delivery" ]]; then
    export SLURM_CPUS_PER_TASK=4 SLURM_JOB_ID=delivery
    bash "$r/code/rebuttal/job.sbatch" release "$code_commit"
fi
cd "$r"
sha256sum delivery/rebuttal_experiments_receipt.json
diff -rq delivery "$base/paper_b_h2_posthoc/tables_rebuttal_v6"
REMOTE

reports="reports/paper_b_v5_rebuttal"
mkdir -p "$checkout/$reports"
rsync -a --checksum "g1:$run/delivery/" "$checkout/$reports/"
git -C "$checkout" add -f "$reports"/EXP0*.tsv "$reports/REBUTTAL_EXPERIMENTS_SUMMARY.md" \
    "$reports/SLURM_REBUTTAL_JOBS.tsv" "$reports/rebuttal_experiments_receipt.json"
if ! git -C "$checkout" diff --cached --quiet; then
    git -C "$checkout" commit -m "Publish Paper B v6 rebuttal results and receipts"
fi
test -z "$(git -C "$checkout" status --porcelain)"
