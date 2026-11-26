"""Submit the exact number of selected final seeds and both CPU scoring contracts."""
import subprocess

from shared import EXP04, ROOT, receipt
from h3_closing_inputs import pin, read
from exp04_fit import SELECTION


def submit(stage, args, script, *options):
    path = ROOT / "code/rebuttal/job.sbatch"
    options = list(options)
    is_array = any(x.startswith("--array") for x in options)
    log = "%x-%A_%a.log" if is_array else "%x-%j.log"
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--job-name=pb6-04-{stage}",
               f"--output={ROOT / 'logs' / log}", *options, str(path), script, *args]
    value = subprocess.check_output(command, text=True).strip()
    with (ROOT / "integrity/submitted.tsv").open("a") as handle:
        print("exp04", stage, value, sep="\t", file=handle)
    return value.split(";")[0]


if __name__ == "__main__":
    plan = read(SELECTION)
    assert plan["total_final_fits"] >= 12 and plan["status"] == "PASS"
    assert len(plan["final_tasks"]) == plan["total_final_fits"]
    assert plan["outer_query_outcomes_loaded"] == plan["external_cohort_access"] == 0
    state = subprocess.check_output(["squeue", "-w", "g3", "-o", "%i %P %j %u %T %N"], text=True)
    print(state, flush=True)
    assert not (EXP04 / "parts_fix_final_dispatch_receipt.json").exists()
    final = submit("final", ["final"], "exp04_fit", "--partition=gpu", "--nodelist=g3", "--gres=gpu:a40:1",
                   "--cpus-per-task=6", "--mem=24G", "--time=00:45:00", f"--array=0-{plan['total_final_fits']-1}%4")
    jobs = {stage: submit(f"score-{stage}", [stage], "exp04_score", f"--dependency=afterok:{final}",
                          "--kill-on-invalid-dep=yes", "--cpus-per-task=8", "--mem=32G", "--time=01:00:00")
            for stage in ("native", "core", "nonheld")}
    receipt(EXP04 / "parts_fix_final_dispatch_receipt.json", {"selection_sha256": pin(SELECTION), "final_job": final,
        "score_jobs": jobs, "gpu_throttle": 4, "total_final_fits": plan["total_final_fits"], "g3_queue_before_submission": state})
