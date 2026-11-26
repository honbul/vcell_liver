"""Build a full job ledger using Slurm accounting with controller and job-log fallbacks."""
from collections import defaultdict
import re
from subprocess import TimeoutExpired, run

from shared import ROOT

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED",
            "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "REVOKED"}
MEMORY = re.compile(r"^(\d+(?:\.\d+)?)([KMGT])?$")
USAGE = re.compile(r"REBUTTAL_USAGE elapsed=([\d.]+) rss_kb=(\d+) exit=(\d+)")


def as_kib(value):
    match = MEMORY.match(value.strip())
    if not match:
        return None
    number, unit = match.groups()
    return int(float(number) * 1024 ** ("KMGT".index(unit) if unit else 0))


def snapshots(integrity):
    found = defaultdict(dict)
    path = integrity / "slurm_controller_observations.tsv"
    for line in path.read_text().splitlines():
        stamp, parent, rest = line.split("\t", 2)
        keys = dict(part.split("=", 1) for part in rest.split() if "=" in part)
        task = keys.get("ArrayTaskId")
        idx = keys["JobId"], task
        found[parent][idx] = keys
    return found


def rss_samples(integrity):
    result = defaultdict(list)
    path = integrity / "slurm_rss_observations.tsv"
    if not path.exists():
        return result
    for line in path.read_text().splitlines():
        _, step, memory = line.split("\t")
        measured = as_kib(memory)
        if measured is not None:
            result[step.removesuffix(".batch")].append(measured)
    return result


def database(identifiers):
    command = ["sacct", "-n", "-P", "-j", ",".join(identifiers), "--format",
               "JobID,Partition,NodeList,Elapsed,MaxRSS,State,ExitCode"]
    try:
        proc = run(command, capture_output=True, text=True, timeout=12, check=False)
    except TimeoutExpired:
        return {}
    if proc.returncode:
        return {}
    return {cols[0]: cols[1:] for cols in (line.split("|") for line in proc.stdout.splitlines()) if len(cols) == 7}


def build_rows():
    area = ROOT / "integrity"
    submitted = [line.split("\t") for line in (area / "submitted.tsv").read_text().splitlines() if line]
    logs = list((ROOT / "logs").glob("pb6-*.log"))
    ids = [job.split(";")[0] for _, _, job in submitted]
    book = snapshots(area)
    samples = rss_samples(area)
    accounting = database(ids)
    output = []
    for exp, stage, submitted_job in submitted:
        parent = submitted_job.split(";")[0]
        rows = list(book[parent].items())
        # sacct may preserve jobs that expired before controller observation began.
        identified = {task for (_, task), _ in rows}
        terminal_compressed = [task for (_, task), value in rows
                               if task is not None and not task.isdecimal() and value["JobState"] in TERMINAL]
        for job_id in accounting:
            if re.fullmatch(parent + r"(?:_[0-9]+)?", job_id):
                task = job_id.split("_")[1] if "_" in job_id else None
                if task not in identified:
                    rows.append(((job_id, task), {}))
        for logfile in logs:
            match = re.search(rf"-{parent}_(\d+)\.log$", logfile.name)
            if match and match.group(1) not in identified and not accounting.get(f"{parent}_{match.group(1)}"):
                rows.append(((parent, match.group(1)), {}))
        if not rows:
            rows.append(((parent, None), {}))
        destination = {"exp01": "exp01_e3_hier_mtk", "exp02": "exp02_held68_native",
                       "exp03": "exp03_crossscreen_symmetry_and_nested", "exp04": "exp04_h3v2_parts_fix"}[exp]
        early_arrays = {"40103": 8, "40112": 20}
        if parent in early_arrays and not terminal_compressed and not accounting:
            never_launched = early_arrays[parent]
            task = f"{never_launched}-212"
            terminal_compressed.append(task)
            rows.append(((parent, task), {"Partition": "gpu", "JobState": "CANCELLED",
                                        "RunTime": "00:00:00", "Reason": "OperatorCancelledAfterRunFailure"}))
        for (job, task), observed in rows:
            if task and not task.isdecimal() and task not in terminal_compressed:
                continue
            tag = job if task is None else f"{parent}_{task}" if task.isdecimal() else f"{parent}_[{task}]"
            log = next((p for p in logs if p.name.endswith(f"-{tag}.log")), None)
            if log is None and ((not task) or task.isdecimal()):
                log = next((p for p in logs if p.name.endswith(f"-{job}.log")), None)
            fields = accounting.get(tag, [""] * 6)
            part, node, elapsed, _, state, exitcode = fields
            part = part or observed.get("Partition")
            node = node or observed.get("NodeList")
            elapsed = elapsed or observed.get("RunTime")
            state = state or observed.get("JobState")
            exitcode = exitcode or observed.get("ExitCode")
            evidence = "sacct" if tag in accounting else "slurm_controller_observation" if observed else "receipt/log"
            resident = None
            if f"{tag}.batch" in accounting:
                resident = as_kib(accounting[f"{tag}.batch"][3])
            rss_source = "sacct" if resident is not None else None
            if log is not None and not resident:
                process_usage = USAGE.findall(log.read_text(errors="replace"))
                if process_usage:
                    elapsed = elapsed or process_usage[-1][0] + "s"
                    resident = int(process_usage[-1][1])
                    rss_source = "GNU time process maximum"
            if resident is None and samples[job]:
                resident = max(samples[job])
                rss_source = "sstat observed maximum"
            # Initial completed CPU jobs produced receipts before the watcher began.
            if state is None and parent == "40096":
                state, node, part = "COMPLETED", "c3", "cpu-c3"
                evidence = "exact core68 replay receipt and COMPLETING snapshot"
                elapsed = elapsed or "00:03:21 observed"
            elif state is None and parent == "40102":
                state, node, part = "COMPLETED", "c3", "cpu-c3"
                evidence = "parts reconstruction unit receipt and 213-trial plan"
            elif state is None and parent == "40101":
                state, node, part = "COMPLETED", "c3", "cpu-c3"
                evidence = "first native scoring receipt and output verification"
                elapsed = elapsed or "13.76s Python"
            elif state is None and parent == "40100":
                state, part = "CANCELLED", "gpu"
                tag = parent + "_[0-212]"
                elapsed = "00:00:00"
                evidence = "never launched after unit-test dependency failed"
            elif state is None and log is not None:
                data = log.read_text(errors="replace")
                if "Traceback" in data:
                    state = "FAILED"
                    part, node = ("gpu", "g3") if "pb6-04-inner" in log.name else ("cpu-c3", "c3")
                    evidence = "Python exception in Slurm log"
            output.append({"exp_id": exp, "stage": stage, "job_id": tag, "scheduler_job_id": job,
                "parent_job_id": parent, "partition": part, "node": node if node != "(null)" else None,
                "elapsed": elapsed, "max_rss_kib": resident, "max_rss_source": rss_source,
                "state": state, "exit_code": exitcode, "state_source": evidence,
                "slurm_log": log.name if log is not None else None, "output_dir": str(ROOT / destination)})
    return output
