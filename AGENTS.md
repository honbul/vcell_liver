# AI Session Entrypoint & Project Guardrails (`vcell_liver`)

## Start Here (New Server / Fresh AI Session)

Read [`docs/NEW_SERVER_AI_HANDOFF_GUIDE.md`](docs/NEW_SERVER_AI_HANDOFF_GUIDE.md) first before taking any action.

- **Current published state (2026-12-18):**
  - **Paper A (`paper_a_h1_anchor/`, tag `paper-a-v27`):** Manuscript `v27` (`PaperA_Manuscript_Source.md` canonical source) and presentation deck `PaperA_v26_LabMeeting_Review4i_EN.pptx` (47 slides). Zero-refit rule: do not refit models, alter reported numbers/CIs, reorder the 39 sequential references, or auto-fill `[To be completed prior to submission]` placeholders without explicit user instruction.
  - **Paper B (`paper_b_h2_multiview/`, tag `paper-b-v15`):** Manuscript `v15`, SI, figures, scripts, and post-hoc audit tables. Preserve registered `E5` GO (991-lineage & 980-family), `E3` NO-GO, and `H3-v2` closing audit NO-GO within the frozen boundary-1 search budget.
- **2-tier workflow (Control Server ↔ `g1` Cluster):**
  - Edit source/code/PPTX locally and push clean commits to `honbul/vcell_liver` (public repo).
  - Run `pdflatex`, `pandoc`, `libreoffice`/`soffice`, figure/post-hoc scripts, and SLURM compute jobs on `g1` (`/mnt/S1/sdata/workbench/Virtual_Cell/gssong/` and `/mnt/S1/sdata/pubdata/Virtual_Cell/`).
  - Pre-decommission `daea` backup (planning docs, specs, conversation logs, untracked prompt, `h3-*.py` scripts) lives privately on `g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/daea_handoff_backup_20261218/` (`chmod 700`, verified via `SHA256SUMS.txt`).
- **3-way sync & public repo security:**
  - Keep `paper_a_h1_anchor/{docs,exports,figures,scripts,tables}` and `paper_b_h2_multiview/{docs,exports,figures,scripts,tables}` 100% SHA-256 identical across local, `g1`, and `origin/main`.
  - Never commit secrets, SSH keys, private IPs, `archive-private/`, private conversation logs, raw datasets, model weights, `_archive/`, or `licob_rho006_exact_r1a/` binary artifacts to this public repository.

---

## Core Scientific & Experimental Guardrails (Inherited)

Read `docs/REPRODUCTION_FIRST_RESEARCH_PLAN.md` and `docs/SLURM_RESTART.md` when working on experimental tracks. Work in dedicated `research/*` branches and separate `g1` run namespaces. Reproduce author baselines faithfully before matched comparisons and validation-driven tuning. Do not use archived in-house code, weights, predictions, preprocessed data or scores without explicit provenance. Public data/author checkpoints require asset provenance. Compare paper metrics only under explicitly matched protocols. Report changes, blocked assets and negative outcomes. Hold out treated results from selection and graph fitting in the common track. Keep count matrices, weights, private materials and predictions on the server. Use Slurm and immutable run IDs; preserve checkpoints, old worktrees and other users' jobs. Commit and push code, contracts and small evidence in stages.
