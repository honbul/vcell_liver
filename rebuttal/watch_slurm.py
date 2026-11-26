"""Capture Slurm controller records before its five-minute terminal retention expires."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time


def watch(root, once):
    directory = root / "integrity"
    submitted = directory / "submitted.tsv"
    records = directory / "slurm_controller_observations.tsv"
    known = {}
    while True:
        identifiers = {row.split("\t")[2].split(";")[0] for row in submitted.read_text().splitlines() if row}
        stamp = datetime.now(timezone.utc).isoformat()
        active = set()
        with records.open("a") as out:
            for parent in sorted(identifiers, key=int):
                res = subprocess.run(["scontrol", "-o", "show", "job", parent], capture_output=True, text=True, check=False)
                for line in res.stdout.splitlines():
                    fields = dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
                    if not fields or not fields.get("JobName", "").startswith("pb6-"):
                        continue
                    if fields.get("JobState") == "RUNNING":
                        active.add(fields["JobId"] + ".batch")
                    key = (parent, fields.get("JobId"), fields.get("ArrayTaskId"))
                    state = (fields.get("JobState"), fields.get("NodeList"), fields.get("ExitCode"))
                    if known.get(key) == state:
                        continue
                    print(stamp, parent, line, sep="\t", file=out)
                    known[key] = state
        if active:
            command = ["sstat", "-n", "-P", "-j", ",".join(sorted(active)), "-o", "JobID,MaxRSS"]
            measured = subprocess.run(command, capture_output=True, text=True, check=False)
            with (directory / "slurm_rss_observations.tsv").open("a") as out:
                for line in measured.stdout.splitlines():
                    fields = line.split("|")
                    if len(fields) == 2 and fields[1]:
                        print(stamp, *fields, sep="\t", file=out)
        if once or (directory / "stop_slurm_observation").exists():
            return
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    watch(args.root, args.once)
