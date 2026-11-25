"""Capture read-only G1 and local Git evidence for the manuscript ledger."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

WORKSPACE = Path(__file__).resolve().parents[2]
OUT = WORKSPACE / "paper_b_h2_multiview/tables/trackb_project_status_snapshot.json"

REMOTE = r'''
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess

b = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong")
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def hashes(paths):
    return {str(p): digest(p) for p in paths}

queue = subprocess.check_output(["squeue", "-h", "-o", "%i %j %T %M %C %R"], text=True)
h3 = b / "nextgen_v2/h3_v2/reports-final-delivery"
h3_score = json.loads((h3 / "score_receipt.json").read_text())
m = b / "vc_build_v1/v0plus-runs/licob-cold-molecular-5ec8ed2"
seals = sorted(m.glob("parts/*.parquet.freeze.json"))
scores = ("source.json", "licob.json", "limore.json")
logs = sorted(m.glob("score-34428_*.log"))
result = {
    "g1_observed_at": datetime.now().astimezone().isoformat(),
    "h3_live_jobs": [row for row in queue.splitlines() if row.split()[1].startswith("ng2-h3-")],
    "h3_delivery_hashes": hashes(h3 / name for name in ("RESULTS.md", "verification.json", "score_receipt.json")),
    "h3_score_passes": h3_score["score_passes"],
    "h3_verdict_line": next(row for row in (h3 / "RESULTS.md").read_text().splitlines()
                            if "CEILING-CONFIRMED" in row),
    "licob_molecular": {
        "path": str(m), "jobs": dict(x.split() for x in (m / "jobs.tsv").read_text().splitlines()),
        "frozen_seals": [{"name": p.name.removesuffix(".freeze.json"), "receipt_sha256": digest(p),
                          "data_exists": p.with_suffix("").with_suffix("").is_file(),
                          "sealed_parquet_sha256": json.loads(p.read_text())["sha256"]} for p in seals],
        "score_log_lines": {x.name: [l for l in x.read_text().splitlines() if "CANCELLED" in l] for x in logs},
        "registered_score_outputs_present": {k: bool(list(m.glob("**/" + k))) for k in scores},
        "active_jobs_matching_ids": [row for row in queue.splitlines()
                                      if row.split()[0].split("_")[0] in ("34427", "34428")],
    },
    "paper_a_h1_e2_hashes": hashes((
        b / "paper_a_h1_posthoc/tables/e2_posthoc_audit_receipt.json",
        b / "nextgen_v2/h1_v2/primary_replay_receipt.json",
        b / "followup_20261124/h1_e2/e2_score_claim.json")),
}
print(json.dumps(result))
'''


def git(path, *cmd):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(path), *cmd], text=True).strip()


def main():
    snap = json.loads(subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "g1", "python3 -c " + shlex.quote(REMOTE)],
        text=True, timeout=35))
    prior = WORKSPACE / "followup_h2_e1e3/reports/followup_h2_e1e3/p0_status_receipt.json"
    former = json.loads(prior.read_text())["LICOB_COLD_MOLECULAR_PROTOCOL"]
    mol = snap["licob_molecular"]
    sealed = {p["name"]: p for p in mol["frozen_seals"]}
    assert len(sealed) == len(former["frozen_predictions"]) == 5
    for p in former["frozen_predictions"]:
        a = sealed[p["artifact"]]
        assert a["data_exists"] and a["receipt_sha256"] == p["receipt_sha256"] and a["sealed_parquet_sha256"] == p["sha256"]
    assert len(mol["score_log_lines"]) == 3 and all(mol["score_log_lines"].values())
    assert mol["jobs"] == former["jobs"] and not any(mol["registered_score_outputs_present"].values())
    local = {}
    for name in ("repo", "nextgen_h1_anchor", "nextgen_h1_v2", "followup_h1_e2", "nextgen_h2_multiview", "nextgen_h2_v2",
                 "followup_h2_e1e3", "followup_h2_e4_loso", "followup_h2_e5_upgrade", "nextgen_h3_v2", "vc_build_v1"):
        path = WORKSPACE / name
        local[name] = {"head": git(path, "rev-parse", "HEAD"), "branch": git(path, "branch", "--show-current"),
                       "status_porcelain": git(path, "status", "--porcelain=v1")}
    for path, hash_value in snap["h3_delivery_hashes"].items():
        match = WORKSPACE / "nextgen_h3_v2/reports/nextgen_h3_v2" / Path(path).name
        assert hashlib.sha256(match.read_bytes()).hexdigest() == hash_value
    assert snap["h3_score_passes"] == 1 and not snap["h3_live_jobs"]
    audit = WORKSPACE / "paper_a_h1_anchor/tables/e2_posthoc_audit_receipt.json"
    assert hashlib.sha256(audit.read_bytes()).hexdigest() == next(
        h for p, h in snap["paper_a_h1_e2_hashes"].items() if p.endswith(audit.name))
    snap.update(local_observed_at_utc=datetime.now(timezone.utc).isoformat(), local_worktrees=local,
                licob_previous_payload_verification_receipt_sha256=hashlib.sha256(prior.read_bytes()).hexdigest())
    with OUT.open("x") as f:
        json.dump(snap, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
