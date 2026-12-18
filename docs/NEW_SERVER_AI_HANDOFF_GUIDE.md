# Virtual Cell Liver (`vcell_liver`) — 새 서버 AI 세션 인계 및 `g1` 협업 가이드

- **작성일:** 2026-12-18 (KST)
- **이전 컨트롤 서버:** `daea` (접속 중단 예정 → 모든 단독 파일 `g1` 백업 완료)
- **GitHub 원격 저장소 (공개 / Public):** `https://github.com/honbul/vcell_liver`
- **지속 연산·빌드·스토리지 클러스터:** `g1` (SLURM 클러스터 + `/mnt/S1/sdata` 공용 NFS)

> **새 AI 세션에게:** 이 문서는 `daea` 서버 종료 후 새 서버에서 처음 열리는 AI 세션(Antigravity, Claude Code, Codex 등)이 이전 맥락을 유실하지 않고 `g1`과 소통하며 논문·발표·실험 작업을 즉시 이어가기 위한 **단일 기준 인계서(Single Source of Truth)**입니다. 작업을 시작하기 전에 0~6장을 순서대로 확인하세요.

---

## 0. 새 AI 세션 즉시 시작 체크리스트 (First 5 Minutes)

### 0.1 사용자 → 새 AI 세션에 붙여넣는 온보딩 프롬프트
새 서버에서 AI 세션을 열면 아래 문구를 그대로 붙여넣어 세션을 부트스트랩하세요.

```text
이 프로젝트는 honbul/vcell_liver 저장소이며, 기존 컨트롤 서버(daea) 종료 후 새 서버로 이전했습니다.
먼저 `AGENTS.md`와 `docs/NEW_SERVER_AI_HANDOFF_GUIDE.md`를 읽고 아래를 점검한 뒤 현재 상태를 요약해 주세요:
1) `git status`, `git log -n 5 --oneline main`, 원격 태그(`paper-a-v28`, `paper-b-v15`) 확인
2) `ssh g1 "hostname && squeue -u gssong && ls -d /mnt/S1/sdata/workbench/Virtual_Cell/gssong/{paper_a_h1_posthoc,paper_b_h2_posthoc,daea_handoff_backup_20261218}"`로 `g1` 연결 및 스토리지 접근 확인
3) `g1`의 `daea_handoff_backup_20261218/MANIFEST.json`으로 백업된 기획서/로그 목록 파악
준비되면 다음 작업을 지시하겠습니다.
```

### 0.2 새 서버 부트스트랩 원샷 명령어
```bash
# 1) 저장소 클론 (main 브랜치 기준)
mkdir -p ~/work/vc_liver && cd ~/work/vc_liver
git clone https://github.com/honbul/vcell_liver.git repo
cd repo
git fetch --all --tags

# 2) g1 SSH 연결 및 주요 경로/SLURM 상태 확인
ssh g1 'hostname && squeue -u gssong && df -h /mnt/S1/sdata && ls -d /mnt/S1/sdata/workbench/Virtual_Cell/gssong/{paper_a_h1_posthoc,paper_b_h2_posthoc,daea_handoff_backup_20261218}'

# 3) g1에 있는 daea 백업 무결성 확인 (선택)
ssh g1 'cd /mnt/S1/sdata/workbench/Virtual_Cell/gssong/daea_handoff_backup_20261218 && sha256sum -c SHA256SUMS.txt | tail -n 5'
```

---

## 1. 프로젝트 현재 상태 스냅샷 (2026-12-18 기준)

### 1.1 Paper A (`paper_a_h1_anchor/` · 태그 `paper-a-v28`)
- **주제:** Pan-cancer 참조 코호트(CTRPv2, GDSC2, PRISM20Q2) 및 탐색적 HCC 코호트(LIMORE, LICOB)에서의 5-anchor 기반 약물 반응 적응(`H1-v2`, `E2`, exact R1a audits).
- **원고 최종본 (`v28`):**
  - 단일 정본 소스: `paper_a_h1_anchor/exports/PaperA_Manuscript_Source.md`
  - 조판/투고 파일: `PaperA_NatureComms_Typeset_v28.pdf`, `PaperA_Supplementary_Information_v28.pdf`, `PaperA_Manuscript_Submission_v28.docx` (동일 바이트의 무버전 파일 포함), `PaperA_v28_Reproducibility_Package.zip`
  - 최근 수정 이력: `paper_a_h1_anchor/docs/PaperA_v27_Revision_Disposition_Log.md` (Fig. 3·Table 1/2/S6·Fig. S6) 및 `paper_a_h1_anchor/docs/PaperA_v28_Revision_Disposition_Log.md` (직접 선행연구 MinDrug·Abdel-Rehim 2025/2026·ScreenDL/ScreenAhead·PPC·ScreenShot·CellHit 원논문·MCRR·BATCHIE 반영, 47개 순차 참고문헌, 중립 6열 Table S1, 직접 비교 실행 가능성 매트릭스; 숫자·CI·판정 변경 0건)
  - **남은 투고 전 작업:** 저자명·소속·교신저자·저자 기여·이해충돌·펀딩의 `[To be completed prior to submission]` 플레이스홀더 기입(사용자 입력 전까지 임의 작성 금지) 및 필요 시 `PaperA_v26_LabMeeting_Review4i_EN.pptx` Slide 47(구버전 Table S1 발췌) 동기화.
- **발표 자료 최종본 (`v26`):**
  - **최신 랩미팅 덱 (47슬라이드, 2026-12-17 최종):** `paper_a_h1_anchor/exports/PaperA_v26_LabMeeting_Review4i_EN.pptx` / `.pdf` (변경 로그: `PaperA_v26_LabMeeting_Review4i_Log.md`)
  - **교수 보고용 덱:** `paper_a_h1_anchor/exports/PaperA_v26_Professor_Briefing.pptx`
  - **방법론 보완 덱 (영/한):** `PaperA_v26_LabMeeting_Methods_Revision_{EN,KO}.pptx` / `.pdf`
  - 발표용 그림 스크립트 3종: `PaperA_v26_LabMeeting_{doseresp,fig2a,fig2b}_talk.py`
- **불변 과학적 원칙 (Zero-Refit Guardrails):**
  - 명시적 재분석 요청 없이 모델 재학습·수치 재반올림·39개 순차 참고문헌 순서 변경·`LICOB` primary weight $\lambda_{\text{sel}} = 0.12$ 변경 금지.
  - 5-anchor 설명 원칙(`Review4i` 확정): 각 적합(fitted) 모델당 하나의 고정 5-약물 패널을 참조 학습 데이터에서 사전 선택하며, 신규 샘플이 자신의 앵커를 고르지 않음(연구 평가에서는 각 outer training fold가 held-out 샘플용 패널을 선택).

### 1.2 Paper B (`paper_b_h2_multiview/` · 태그 `paper-b-v15`)
- **주제:** Multi-view 및 cross-platform perturbation-to-DRP (`H2-v2`, `E1/E3/E4/E5`, `paper-b-v5-rebuttal`, Track B post-hoc 감사, H3-v2 closing audit 연결).
- **원고 최종본 (`v15`):**
  - 소스 및 조판: `paper_b_h2_multiview/exports/PaperB_Manuscript_Source.md`, `PaperB_NatureComms.tex`, `PaperB_Supplementary_Information.tex`
  - 최종 산출물: `PaperB_NatureComms_Typeset_v15.pdf`, `PaperB_Supplementary_Information_v15.pdf`, `PaperB_Manuscript_Submission_v15.docx`
  - 핵심 감사 원장: `paper_b_h2_multiview/docs/PAPER_B_POSTHOC_AUDIT_AND_CLAIM_LEDGER.md`, `paper_b_h2_multiview/docs/H3V2_CLOSING_AUDIT_AND_PAPER_B_BRIDGE.md`, `paper_b_h2_multiview/docs/E1_E4_E5_PAIRED_AUDIT.md`, `paper_b_h2_multiview/docs/PAPER_B_ERRATA_AND_SCHEMA_SUPPLEMENT.md`
- **불변 판정 원칙:**
  - `E5`: 991-lineage(재현 오차 0.0) 및 980-family 민감도 모두 **GO** 유지. 단, 등록 스크린 내 LINCS 관측 약물의 개인화를 주 근거로 쓰고 Top-5 추천은 스크린·fold별 손실(예: GDSC2 fold 1 ΔNDCG@5 −0.1653)과 함께 정직하게 제시.
  - `E3`: 등록 판정 **NO-GO** 보존.
  - `H3-v2` closing audit: **NO-GO within the frozen boundary-1 search budget** (Slurm 잡 `39221`/`39222`, 기계 재현 최대 절대오차 `0.0`).

### 1.3 핵심 Git 브랜치 및 태그 맵
전체 **61개 브랜치**(`main` + 60개 `research/*`)가 `origin`에 100% 동기화되어 있습니다.

| 브랜치 / 태그 | 역할 |
|---|---|
| `main` | 공식 통합 브랜치 (`paper_a_h1_anchor/`, `paper_b_h2_multiview/`, `docs/`, `AGENTS.md`, 공통 코드) |
| `paper-a-v28` (tag) | Paper A v28 직접 선행연구 보완·중립 6열 Table S1·47개 순차 참고문헌 반영 시점 (`paper-a-v23`~`v27` 이력 태그 포함) |
| `paper-b-v15` (tag) | Paper B v15 원고·SI·그림·스크립트·감사 표 전체 반영 시점 |
| `research/nextgen-h1-v2`, `research/followup-h1-e2` | Paper A 핵심 실험 (`H1V2_METRICS.tsv`, `E2_METRICS.tsv` 포함) |
| `research/nextgen-h2-v2`, `research/followup-h2-e1e3`, `research/followup-h2-e4-loso`, `research/followup-h2-e5-upgrade` | Paper B 핵심 실험 (`E3_METRICS.tsv`, `E5_TAU_AND_PARETO_DIAGNOSTIC.tsv` 등 포함) |
| `research/paper-b-v5-rebuttal-experiments` | Paper B v5 리버털 실험 코드 및 리포트 (`1a364793`) |
| `research/nextgen-h3-v2`, `research/nextgen-h3-v2-closing-audit` | H3-v2 실험 및 최종 마감 감사 (`33913b56`) |
| `research/phase2-v2` | 이전 `repo` 체크아웃 기준선 (연구 브랜치 파생 베이스) |

---

## 2. 새 컨트롤 서버(AI 세션) ↔ `g1` 협업 아키텍처

이 프로젝트는 **2-티어 구조**로 운영합니다.

```text
[새 서버: AI 세션 호스트 (기존 daea 역할)]          [g1 클러스터: 연산 · 빌드 · 대용량 스토리지]
 - AI 에이전트(Antigravity / Codex / Claude)         - /mnt/S1/sdata (857 TB NFS, ~205 TB 여유)
 - Git clone (honbul/vcell_liver)                    - SLURM GPU(g1~g4) & CPU(c3~c5) 연산
 - 원고(.md/.tex) · 코드 · PPTX 편집                 - pdflatex / pandoc / libreoffice / pdftoppm
 - Git commit / tag / push 관리                      - 모든 원시 데이터 · 체크포인트 · 논문 미러
            │                                                        ▲
            └─────────────── ssh g1 / rsync (양방향 동기화) ──────────┘
```

### 2.1 새 서버 초기 설정 체크리스트
1. **SSH 설정 (`~/.ssh/config`)**
   - `g1`에 대한 개인 SSH 키는 사용자가 안전한 오프라인/직접 경로로 새 서버에 복사하세요(공개 Git 저장소 저장 금지).
   - `~/.ssh/config`에 별칭 `g1`을 아래처럼 구성하면 기존 명령어와 스크립트를 수정 없이 그대로 쓸 수 있습니다:
     ```sshconfig
     Host g1
         HostName <G1_HOST_OR_IP>
         User gssong
         IdentityFile ~/.ssh/<YOUR_PRIVATE_KEY>
         ServerAliveInterval 60
         ServerAliveCountMax 5
         ControlMaster auto
         ControlPath ~/.ssh/cm-%r@%h:%p
         ControlPersist 10m
     ```
   - 연결 확인: `ssh g1 'hostname && whoami'` → `G1` / `gssong` 출력 확인.
2. **Git 설정**
   - `git clone https://github.com/honbul/vcell_liver.git` (푸시용 credential 또는 GitHub SSH 키 등록).
   - `main`은 논문/문서/공식 통합용으로 두고, 신규 실험 브랜치가 필요하면 `git worktree add ../<dir> <branch>`로 별도 워크트리를 파서 작업하세요.
3. **새 서버 로컬 패키지 (최소 요구 사항)**
   - 필수: `git`, `rsync`, `ssh`, `python3`
   - 선택(PPTX 로컬 편집/시각 검수 시): `pip install python-pptx matplotlib pillow pypdf` 및 `poppler-utils` (`pdftotext`, `pdftoppm`)
   - **중요:** `pdflatex`, `pandoc`, `libreoffice`(`soffice`), `gs`, `pdftoppm`, `pdftotext`는 **`g1`에 이미 모두 설치**되어 있습니다. 새 서버에 TeX Live나 LibreOffice를 무겁게 깔지 않아도 `rsync` + `ssh g1`으로 모든 PDF/DOCX/PPTX 렌더링을 바로 수행할 수 있습니다.

---

## 3. `g1` 스토리지·데이터·실행환경 지도

### 3.1 핵심 2대 스토리지 루트
- **개인 연구 워크벤치:** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/`
- **공용 데이터셋·사전학습 모델:** `/mnt/S1/sdata/pubdata/Virtual_Cell/`
  - **2026-12-02 구조 정리 완료:** 상세 이전 기록과 심볼릭 링크 매핑은 `g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/MOVED_20261202_pubdata_to_workbench.md`를 참고하세요.
  - 주요 공용 자산: `CMap2020_Level3`, `GEO/GSE97098`, `GEO/GSE149614`, `LCCL`, `Norman2019`, `annotation`, `models/{Geneformer-V2-104M,Geneformer-V2-104M_CLcancer,LiverCT,scgpt-whole-human}`, `MSigDB`, `Replogle2022`, `scPerturb`, `biogrid`, `reactome`, `signor`, `string` 등.

### 3.2 `g1` 워크벤치 주요 디렉터리 (`.../Virtual_Cell/gssong/`)

| 경로 | 내용 | 비고 |
|---|---|---|
| `paper_a_h1_posthoc/` | Paper A 전체 미러 (`docs`, `exports`, `figures`, `scripts`, `tables`, `_archive`, `licob_rho006_exact_r1a`) | Git `paper_a_h1_anchor/`와 199/199 SHA-256 일치 + `_archive`·`licob_rho006_exact_r1a` 포함 |
| `paper_b_h2_posthoc/` | Paper B 전체 미러 (`docs`, `exports`, `figures`, `scripts`, `tables`, `_archive`) | Git `paper_b_h2_multiview/`와 90/90 SHA-256 일치 + `_archive` 포함 |
| `daea_handoff_backup_20261218/` | **`daea` 단독 파일 전체 백업** (`chmod 700`) | 110+개 파일, `SHA256SUMS.txt`, `MANIFEST.json` 포함 (7장 참고) |
| `nextgen_v2/{h1_v2,h2_v2,h3_v2}/` | H1-v2, H2-v2, H3-v2 핵심 체크포인트·점수·예측 (~511 GB) | Paper A/B Figure·사후 감사 원본 입력 |
| `followup_20261124/` | `h1_e2`, `h2_e1e3`, `h2_e4_loso`, `h2_e5_upgrade` 실행 산출물 | Paper A/B 후속 검증 점수 |
| `followup_20261126/` | `paper_b_v5_rebuttal` 실행 산출물 | Paper B 리버털 점수 |
| `confirm_20261123/`, `vc_build_v1/`, `vcell_liver*` | 과거 라운드(R1~R19, DILI, HCC) 실험 디렉터리 및 venv | 심볼릭 링크 보존 필수 |
| `archive-private/` | 2026-11-05 레거시 패치 및 11/19~20 환경 동결 파일 | 비공개 보관 |

### 3.3 `g1` 설치된 빌드 도구 및 Python 환경
- **문서·발표 빌드 도구:** `/usr/bin/pdflatex`, `/usr/bin/pandoc`, `/usr/bin/soffice` (`libreoffice`), `/usr/bin/pdftoppm`, `/usr/bin/pdftotext`, `/usr/bin/gs`
- **Python / Conda 환경:**
  - `/usr/bin/python3` (Python 3.10.12 — `numpy 1.26.2`, `pandas 1.5.0`, `scipy 1.10.1`, `matplotlib 3.7.2`, `torch 1.13.1`, `openpyxl`, `lxml`)
  - `/usr/local/anaconda3/bin/python` (Python 3.10.10 — `numpy 2.0.2`, `pandas 1.5.3`, `scipy 1.10.0`, `matplotlib 3.7.0`, `torch 2.4.1`)
  - 프로젝트 전용 venv (각 프로젝트 `sbatch` 스크립트 참조):
    - `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/vcell_liver/.venvs/vcell-runtime310`
    - `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/vcell_liver_evidence_gated_r7/assets/envs/xpert`
    - `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/vcell_liver_feedback_20261110/assets/envs/pie/py312`

---

## 4. `g1` SLURM 클러스터 운영 규칙

### 4.1 파티션 및 노드 구성 (`sinfo` 기준)

| Partition | Nodes | GPU (GRES) | Time Limit | 용도 |
|---|---|---|---|---|
| `gpu*` | `g1` | `gpu:a30:4` | 30일 | GPU 학습/평가 |
| `gpu*` | `g2` | `gpu:a30:8` | 30일 | GPU 학습/평가 |
| `gpu*` | `g3` | `gpu:a40:8` | 30일 | GPU 학습/평가 |
| `gpu*` | `g4` | `gpu:a100:8` | 30일 | 대형 GPU 학습/평가 |
| `cpu` / `cpu-c3` | `c3`, `c4`, `c5` (`cpu`는 `g1,g2` 포함) | (CPU 전용) | 30일 | Post-hoc 감사, 부트스트랩 CI, Figure 생성 |
| `cpu-g34` | `g3`, `g4` | GPU 노드 CPU 슬롯 | 30일 | 대용량 메모리 CPU 작업 |

### 4.2 필수 안전 수칙
1. **실행 전 상태 확인:** `ssh g1 'squeue -u gssong && sinfo -o "%P %a %D %G %N %t"'`
2. **Slurm accounting 주의 (`docs/SLURM_RESTART.md`):** `sacct` 타임아웃은 잡 실패를 의미하지 않습니다. 반드시 `squeue` + `scontrol show job <id>` + 프로젝트 로그 파일로 실제 상태를 판별하세요.
3. **비파괴 원칙:** 다른 사용자 잡, 기존 워크트리, 기존 동결 체크포인트·예측 결과는 절대 덮어쓰거나 삭제하지 마세요.
4. **불변 Run ID:** 모든 신규 `sbatch` 작업은 고유한 새 run ID와 출력 디렉터리를 사용하고, 완료 영수증(`receipt.json` 등)과 소형 요약 표만 Git에 커밋하세요.
5. **무거운 연산 금지 (로그인 노드):** `g1` 로그인 셸에서는 `pdflatex`/`pandoc`/`soffice`/경량 검증 스크립트만 직접 실행하고, 수 분 이상 걸리는 학습·부트스트랩·재채점은 반드시 `sbatch`로 제출하세요.

---

## 5. 작업 유형별 표준 워크플로우

### 5.1 Paper A 원고 수정 → `g1` 빌드 → 검증 → 3자 동기화
> **핵심:** Paper A의 본문 수정은 `exports/PaperA_Manuscript_Source.md`를 정본으로 편집하고, `scripts/build_paper_a_v20.sh`가 `sync_paper_a_v20_typeset.py`를 호출해 `.tex`를 자동 동기화한 뒤 PDF 2종 + DOCX를 함께 생성합니다.

```bash
# 1) 새 서버 로컬에서 paper_a_h1_anchor/ 수정 후 g1으로 동기화 (주의: _archive, licob_rho006_exact_r1a 보존을 위해 --delete는 하위 디렉터리 단위로만 사용)
for sub in docs exports figures scripts tables; do
  rsync -av --delete --exclude='__pycache__' --exclude='*.pyc' \
    ./paper_a_h1_anchor/$sub/ \
    g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/$sub/
done

# 2) g1에서 빌드 및 자동 검증 실행
ssh g1 'cd /mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc && bash scripts/build_paper_a_v20.sh && python3 scripts/verify_paper_a_v20.py'

# 3) 빌드된 산출물(PDF/DOCX/tex/tables)을 로컬로 회수
rsync -av g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/exports/ ./paper_a_h1_anchor/exports/
rsync -av g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/tables/  ./paper_a_h1_anchor/tables/

# 4) 3자(로컬 ↔ g1 ↔ Git) SHA-256 확인 후 커밋·푸시 (필요 시 버전 태그 paper-a-v27 등 부여)
```

- **알려진 주의사항:** 2단 PDF에서 `pdftotext`가 단 순서를 다르게 추출할 수 있으므로 문단 순서 검증은 선형 DOCX(`word_flat`) 기준으로 확인합니다(`verify_paper_a_v20.py`에 이미 반영됨).

### 5.2 Paper A 발표 자료(PPTX/PDF) 수정 및 시각 검수
- **최신 기준 파일:** `paper_a_h1_anchor/exports/PaperA_v26_LabMeeting_Review4i_EN.pptx` (47 slides)
- 새 리비전은 기존 파일을 덮어쓰지 말고 `Review4j_EN.pptx`처럼 버전 접미사를 올려 보관하고, 변경 내역 로그(`*_Log.md`)를 함께 남기는 기존 관례를 따르세요.
- **PDF 변환 및 슬라이드 이미지 검수 (`g1` 활용):**
  ```bash
  # 로컬에서 수정한 PPTX를 g1로 전송 후 PDF 및 PNG 렌더링
  rsync -av ./paper_a_h1_anchor/exports/PaperA_v26_LabMeeting_Review4j_EN.pptx \
    g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/exports/

  ssh g1 'cd /mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/exports && \
    soffice --headless --convert-to pdf PaperA_v26_LabMeeting_Review4j_EN.pptx && \
    mkdir -p /tmp/ppt_check && pdftoppm -png -r 150 PaperA_v26_LabMeeting_Review4j_EN.pdf /tmp/ppt_check/slide'

  # 렌더링된 PDF 회수 (시각 검수 필요 시 해당 슬라이드 PNG도 회수해 이미지로 직접 확인)
  rsync -av g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/exports/PaperA_v26_LabMeeting_Review4j_EN.pdf \
    ./paper_a_h1_anchor/exports/
  ```
- **시각 검수 체크 항목:** 슬라이드 오버플로/텍스트 겹침 여부, 약물명 중간 줄바꿈 금지, 내부 링크 및 슬라이드 번호 일치, 발표자 노트(speaker notes)와 본문 일관성.

### 5.3 Paper B 원고 수정 → `g1` 빌드 → 3자 동기화
Paper B(`paper_b_h2_multiview/`)는 `PaperB_Manuscript_Source.md`, `PaperB_NatureComms.tex`, `PaperB_Supplementary_Information.tex`를 편집한 뒤 `g1`에서 빌드합니다.

```bash
# 1) 로컬 수정분 → g1 동기화
for sub in docs exports figures scripts tables; do
  rsync -av --delete --exclude='__pycache__' --exclude='*.pyc' \
    ./paper_b_h2_multiview/$sub/ \
    g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/$sub/
done

# 2) g1에서 LaTeX 3-pass + Pandoc + style_docx.py 실행
ssh g1 'cd /mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/exports && \
  for name in PaperB_NatureComms PaperB_Supplementary_Information; do \
    for pass in 1 2 3; do pdflatex -halt-on-error -interaction=nonstopmode "$name.tex" >/dev/null; done; \
  done && \
  cp PaperB_NatureComms.pdf PaperB_NatureComms_Typeset.pdf && \
  cp PaperB_NatureComms.pdf PaperB_NatureComms_Typeset_v15.pdf && \
  cp PaperB_Supplementary_Information.pdf PaperB_Supplementary_Information_v15.pdf && \
  pandoc --fail-if-warnings --from=markdown PaperB_Manuscript_Source.md -o PaperB_Manuscript_Submission.docx && \
  python3 style_docx.py PaperB_Manuscript_Submission.docx && \
  cp PaperB_Manuscript_Submission.docx PaperB_Manuscript_Submission_v15.docx'

# 3) 산출물 회수 후 SHA-256 3자 일치 확인 및 Git 커밋·푸시
rsync -av g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/exports/ ./paper_b_h2_multiview/exports/
```
*(버전 승격 시 `v15`를 새 버전 번호로 갱신하고 `style_docx.py` 푸터 및 `.tex` 헤더/푸터 버전을 함께 일치시키세요.)*

### 5.4 Figure 재생성 및 Post-hoc 감사 재실행
- `make_paper_a_v25_figures.py`, `make_paper_b_v14_figures.py`, `run_exact_r1a_pipeline.py`, `trackb_*.py`, `h3_closing_*.py` 등은 `g1`의 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/...` 경로를 직접 참조합니다.
- 따라서 **새 서버 로컬이 아니라 `g1`에서 실행**하는 것이 정석입니다:
  - 경량 Figure 스크립트: `ssh g1 'cd .../paper_a_h1_posthoc && python3 scripts/make_paper_a_v25_figures.py'`
  - 무거운 감사/부트스트랩 스크립트: `scripts/trackb_cpu.sbatch`, `scripts/h3_closing_cpu.sbatch` 등을 참고해 `sbatch`로 실행.

### 5.5 3자 SHA-256 정합성 검증 규칙 (로컬 ↔ `g1` ↔ `origin/main`)
Paper A/B 변경을 푸시한 뒤에는 항상 아래 5개 추적 디렉터리(`docs`, `exports`, `figures`, `scripts`, `tables`, `_archive` 및 `__pycache__`/`*.pyc` 제외) 기준으로 **로컬 ↔ `g1` ↔ `origin/main` 3자 파일 수 및 SHA-256 100% 일치**를 확인하세요.
- 2026-12-18 기준 검증선: Paper A `199/199` PASS, Paper B `90/90` PASS (총 `289/289` 일치).

---

## 6. AI 세션 필수 보안·운영 가드레일

1. **공개 저장소(`honbul/vcell_liver`) 보안 엄수**
   - 아래 항목은 **절대 Git에 커밋하지 마세요** (`g1` 비공개 백업 폴더에만 보관):
     - SSH 키, 비밀번호, API 토큰, 내부 사설 IP/포트 정보
     - `archive-private/`, 개인 대화 원문 로그(`SESSION_CONVERSATION_LOG_*.md`), 저작권 외부 PDF(`cmh-2026-0820 (1).pdf`)
     - 대용량 원시 데이터셋, 모델 가중치(`.pt`/`.ckpt`), 전체 예측 텐서, `licob_rho006_exact_r1a/` `.pkl`/`.npz` 900개, `_archive/` 구버전 초안
2. **GitHub 파일 크기 제한:** 단일 파일 50 MiB 이상 경고 / 100 MiB 초과 푸시 차단. 대용량 산출물은 `g1`에 두고 Git에는 코드·설정·경량 표(`tables/`, `reports/`)·최종 논문/발표 파일만 반영하세요.
3. **사실 기반 보고 및 비추정 원칙:** 파일 경로, 커밋 해시, 수치, Slurm 잡 상태는 실제 명령으로 확인한 값만 보고하고, 확인되지 않은 내용은 추측하지 마세요.
4. **사용자 커뮤니케이션:** 사용자에게는 간결한 한국어로 보고하고, 참조 파일과 GitHub 커밋/파일 링크를 명확히 제시하세요.

---

## 7. `daea` 서버 이탈 전 백업 인벤토리 (`g1` 보관)

`daea` 접속 중단 전, GitHub에 없는 `daea` 단독 파일 전량을 `g1`에 백업하고 무결성을 검증했습니다.

1. **`g1:/mnt/S1/sdata/workbench/Virtual_Cell/gssong/daea_handoff_backup_20261218/`** (`chmod 700`, 비공개)
   - `workspace_top_level/`: 기존 `/home/gsun/work/vc_liver` 최상위 단독 기획서·작업지시서(`CODEX_*.md`, `CLAUDE_*.md`, `GEMINI_*.md`, `VCELL_*_PLAN*.md`, `H3V2_CLOSING_AUDIT_SPEC.md`, `TRACK_B_PAPERB_POSTHOC_AUDIT_SPEC.md`), `SESSION_CONVERSATION_LOG_2026-11-18_to_2026-11-25.md`, `mds/`, `HCC_*`, `VCELL_NEXT3_*`, `r19-audit-evidence-2026-11-21/`, `archive-private/`, `dir_path`, `cmh-2026-0820 (1).pdf` 등 52개 항목
   - `repo_untracked/`: `VCELL_LIVER_PROGRESS_REVIEW_AND_CORRECTION_PROMPT_v3.md`
   - `nextgen_h3_v2_tmp_scripts/`: `h3-live-training-audit.py`, `h3-review-boundary-2-dispatch.py`, `h3-verify-b2-primary-cpu.py`, `h3-verify-cell-replays.py`
   - `NEW_SERVER_AI_HANDOFF_GUIDE.md` (본 가이드 사본)
   - `SHA256SUMS.txt` & `MANIFEST.json` (`sha256sum -c SHA256SUMS.txt`로 전수 검증 가능)
2. **Paper A / Paper B `_archive` 미러링 완료:**
   - `g1:.../paper_a_h1_posthoc/_archive/` (206개 파일, 누락 14건 동기화 완료)
   - `g1:.../paper_b_h2_posthoc/_archive/` (126개 파일, 누락 68건 동기화 완료)
3. **의도적으로 백업하지 않은 재생성 가능 캐시 (`daea` 잔류 후 폐기 가능):**
   - `daea:/home/gsun/work/vc_liver/nextgen_h3_v2/tmp/` 내 30 GB 로컬 리플레이 캐시(`daea-huber-20261125*`) — 최종 H3-v2 실험 결과·체크포인트는 `g1:nextgen_v2/h3_v2` 및 Git에 이미 보존되어 있음.
   - `vc_build_v1/.venv` (575 MiB), `miniforge3` 로컬 가상환경 — 새 서버 또는 `g1` 환경으로 대체.
