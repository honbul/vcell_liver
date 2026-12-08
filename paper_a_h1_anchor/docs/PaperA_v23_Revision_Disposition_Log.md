# Paper A v23 Revision Disposition Log (R1–R5 & GitHub Sync)

- **Date:** 2026-12-08
- **Revision:** `v22 -> v23`
- **Canonical Source:** `exports/PaperA_Manuscript_Source.md`
- **Primary Outputs:** `exports/PaperA_Manuscript_Submission_v23.docx`, `exports/PaperA_NatureComms_Typeset_v23.pdf`, `exports/PaperA_Supplementary_Information_v23.pdf` (plus byte-identical unversioned copies), `exports/PaperA_v23_Reproducibility_Package.zip`, `tables/source_data/`, `tables/v23_format_verification.json`, `tables/PAPER_A_V23_ARTIFACT_PROVENANCE.tsv`
- **Public Repository Sync:** Archived under `paper_a_h1_anchor/` on `main` (and tag `paper-a-v23`) in `https://github.com/honbul/vcell_liver`.
- **Preserved Invariants:** Zero changes to scientific metrics, 95% CIs, Table S14, figure/table order, HCC comparison scope, LICOB $\lambda_{\text{sel}} = 0.12$ (primary) / $0.06$ (sensitivity) separation, or original `PASS`/`PASS*`/`Fail` shortlist gate criteria. Unadopted optional suggestions (`n <= 50` rule, Family C attribution, AUROC/AUPRC inline repetition, Abstract control sentences, LICOB `0.06` primary switch) were intentionally excluded.

## Summary Disposition Table (R1–R5)

| Item | Applied | Locations / Files Updated | Remaining Items |
| :--- | :--- | :--- | :--- |
| **R1 References** | Yes | Removed uncited Ref. 36 (Kuenzi et al.), renumbered 37→36 (Zhang et al., Methods §4.3 `[6,7,36]`) and 38→37 (Järvelin & Kekäläinen, Methods §4.4 `[37]`) across Markdown, DOCX, and Main PDF; automated verification confirms all 37 references `1..37` are cited with zero uncited entries and all non-citation numbers (e.g., LICOB `n = 38`) unchanged. | None |
| **R2 Availability Headings** | Yes | Converted `## 4.5 Data availability` and `### Code availability` to unnumbered peer Heading 2 standalone sections (`## Data availability` and `## Code availability`) matching the Typeset PDF and Nature Communications structure without adding `4.6`. Verified in DOCX XML (`Heading2` for both). | None |
| **R3 Abstract 2D Scope** | Yes | Updated Abstract sentence to *"Retrospective subsampling of viability data from two-dimensional cell cultures identified multi-concentration designs that met the top-five ranking criteria and would require 42.6–58.1% fewer wells for anchor assays. Some of these designs reduced per-drug correlation."* preserving two-sentence structure, `retrospective`, `would require`, and trade-off phrasing. | None |
| **R4 Availability Prose & Live Package** | Yes | Concisely streamlined Main Text `Data availability` and `Code availability` (removing internal `G1 execution copy`, glob lists, and receipt paths from main prose) while preserving all four core commits (`fa64b59`, `37d4f29`, `6f6d843`, `1912b5d`), scorer SHA-256 digests, script names, and receipts in Supplementary Methods S3. Built integrity-verified `exports/PaperA_v23_Reproducibility_Package.zip` and pushed `paper_a_h1_anchor/` to `honbul/vcell_liver` (`main` + tag `paper-a-v23`). | Archival DOI (e.g., Zenodo) and author/affiliation/correspondence/contributions/COI/funding `[To be completed prior to submission]` placeholders await author finalization prior to submission. |
| **R5 Sync & Visual QA** | Yes | Rebuilt DOCX, Main PDF, and Supplementary PDF from the single canonical Markdown source; retained all working LaTeX/OMML equations untouched; visually verified modified pages and confirmed 100% SHA-256 parity between local, `g1`, and the pushed GitHub package. | None |
