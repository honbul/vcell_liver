# Paper A v26 Lab Meeting · Review4f 변경 내역

- 기준 파일: `PaperA_v26_LabMeeting_Review4d_EN.pptx` (44장 = 본문 21 + 부록 구분 1 + A1–A22)
- 적용 요청: `PaperA_v26_Review4d_Integrated_Revision_Request.md` R01–R15
- 결과: `PaperA_v26_LabMeeting_Review4f_EN.pptx` / `.pdf` (44장, 번호 체계 변경 없음)
- 참고: 같은 폴더의 `Review4e`는 같은 요청서를 다른 작업자가 별도로 반영한 버전입니다. 이번 파일과는 독립적입니다.

## 슬라이드별 변경

| 슬라이드 | 요청 ID | 실제 수정 내용 |
|---|---|---|
| 3 | R04 | 상단 줄을 `Clinical motivation: Choose effective drugs with limited tumor material.`로 바꿨습니다. 공통 행은 `Measurements used`입니다. 가운데 카드는 `Test a drug panel` / `Measured drug responses` / `Larger panels require more cells and assay capacity`로 바꿨습니다. This study 카드는 `Tested in cell lines and organoids` / `Baseline RNA + five drug responses` / `Five drugs measured per sample`로 바꿨습니다. RNA 카드의 단점은 `Leaves response variation unexplained`입니다. 질문은 `Can 5 measured drug responses improve…`로 바꿨습니다. 노트는 요청서의 연결 문장(세포주·오가노이드에서의 후향적 검증)으로 교체했습니다. |
| 5 | R05, R13 | 열 제목을 `Model inputs`로 바꿨습니다. `Drug structure and targets`는 유지했습니다. 노트에 약물 정보는 고정 drug library 정보이고 새 표본에서 측정하지 않는다고 적었습니다. 학습 데이터는 `observed response profiles from the training samples`(결측은 masking)로 바꿨습니다. 출력 아래 표기는 `60-drug evaluation panel`입니다. |
| 6 | R01, R13 | 도식을 다시 그렸습니다. 상단 카드는 네 개로 나눴습니다(Pan-cancer / HCC within cohort / Reduced-well / LIMORE → LICOB). 앞의 두 카드만 하단 **`Within-cohort workflow for Dual`** 틀로 연결했습니다. 뒤의 두 카드는 점선 테두리로 표시하고 `Separate paths: not refit in the workflow below`를 붙였습니다. 각 카드 문구는 다음과 같습니다. Reduced-well은 `Reuse fitted predictors and fixed splits`입니다. Transfer는 `LIMORE reference / Five anchors per LICOB donor / No LICOB training donors or target RNA`입니다. Split 상자에 `Tissues not held out`를 넣었고, 2b는 `Scored-drug responses hidden`입니다. B1·K=0·B2 대조는 within-cohort 틀 안에만 둡니다. 노트에서 `all tracks share`를 삭제하고 요청서의 기준 문장으로 교체했습니다. |
| 7 | R09, R13 | 하단 문구를 두 줄로 바꿨습니다. `Roles…: anchors = input · training folds = labels` / `Held-out scored-drug responses: hidden during prediction, then scored`. Missing 상자는 `Left empty, never filled in. Only measured responses are scored`로 바꿨습니다(R13 보충 설명을 여기서 한 번). 노트에서는 held-out 표본의 anchor는 관측 입력이라고 밝혔고, 최종 예측 단계의 masking과 과거 개발 과정의 노출을 구분했습니다. |
| 8 | R13 | 띠 제목과 라벨을 `60-drug evaluation panel`로 맞췄습니다. 노트도 같습니다. |
| 10 | R10 | Per-drug ρ 설명을 `Agreement of predicted and measured sample ranks`로 바꿨습니다(한 줄). 전반적 민감도의 영향은 노트로 옮겼습니다. |
| 11 | R13, R15 | 범례 캡션에서 곡선별 입력을 풀어 썼습니다(Dual = RNA + anchors 등). 약어 줄은 K, B2, B0 세 가지로 줄였습니다. |
| 12 | R13, R14 | 노트에 Family A 회수 문장을 넣었습니다(A4의 별도 fixed-family 비교에서 NDCG@5·per-drug ρ 최고 점추정치). 본문의 0.523은 nested-selected 주 분석 값이고 Family A 결과가 아니라는 점, 그리고 점추정치일 뿐 우월성 검정이 아니라는 점도 명시했습니다. 본문 수치는 변경하지 않았습니다. |
| 13 | R11, R15 | 결론 줄을 `Interaction ρ improved; mean top-five recovery increased by about 0.07 drugs per sample.`로 바꿨습니다. 모델 사전은 삭제하고 `Precision@5 = top-five recovery ÷ 5`만 남겼습니다. 노트의 "practically small" 표현도 관찰값 표현으로 바꿨습니다. |
| 14 | R15 | 오른쪽 키에서 Dual/B1 정의를 삭제했습니다. `Stratum`, `n/e`만 남겼습니다. |
| 15 | R15 | 약어 줄에서 B1 정의를 삭제하고 B0을 `drug-mean baseline`으로 줄였습니다. |
| 16 | R03, R15 | Fail 칸을 `Fail` / `Unmet criteria:` / `P@5 non-inferiority` / `NDCG@5 superiority vs B1`로 바꿨습니다. 노트에 CI 기준의 판정을 적었습니다. P@5 점추정치 −0.0107은 margin 안에 있었지만 하한 −0.0210이 margin −0.020을 넘었습니다. NDCG@5는 +0.0033이었지만 하한이 −0.0002였습니다. 네 자리 표기는 유지했습니다. 약어 줄은 `Unmet = paired 95% CI did not meet the criterion (A10)`입니다. |
| 17 | R06, R15 | 제목을 `Most of the GDSC2 decrease occurred when full-curve responses were recomputed`로 바꿨습니다. 하단 문장은 `Recomputation jointly changed AUC estimation, normalization, QC and calibration.`입니다. 노트에서 76%는 이 묶음 단계에서 관찰된 차이의 비중이라고 설명했습니다. 점 그래프, 단계별 paired CI, 76%·24%는 유지했습니다. Dual 정의 줄은 삭제했습니다. |
| 18 | R02, R12, R15 | 키를 `B2* = sample-wide shift control using Dual’s five anchors`로 바꿨습니다(B1 한정 삭제). 노트에 요청서 문장을 넣었습니다(B2는 선택된 base B0 또는 B1을 쓰고, exact-anchor 비교는 base를 고정한 채 Dual의 anchor로 shift 추정). Transfer 상자는 `Five measured anchors / per LICOB donor / No target RNA`로 나눴습니다. `ΔP@5`는 `ΔPrecision@5`로 풀어 써서 P@5 정의를 없앴습니다. Dual−B2* 수치는 유지했습니다. |
| 19 | R02, R07, R15 | HCC 항목을 `Within-cohort per-drug ρ improved over RNA alone. / Per-drug gains over B2* and top-five gains over RNA alone remain uncertain.`로 바꿨습니다. `Reference size, biology and assay changed together`는 20번과 노트로 넘겼습니다. 하단 모델 사전(B2 = B1 + …)을 삭제했고, 세미콜론 한 곳도 없앴습니다. |
| 20 | R08 | 노트의 선행 연구 문장을 `A22 compares related approaches by their inputs, adaptation requirements and prediction targets`로 바꿨습니다(동일 조건 benchmark가 아니라는 점 포함). 본 연구의 입력과 평가 목표 설명으로 연결했습니다. |
| 21 | R02 | 노트의 HCC 요약을 `advantage over B2 star`로 맞췄습니다. |
| A2 (24) | R13 | 노트에 평가 패널 표기와 표본별 채점 조건을 적었습니다. |
| A6 (28) | R02 | 분석별 base를 적었습니다(pan 9/9 B1, LIMORE 2/3 B1, LICOB 2/3 B1, transfer B0). B2*에는 선택된 base를 유지하고 Dual의 다섯 anchor로 shift를 추정한다는 bullet을 추가했습니다. 노트도 같습니다. |
| A9 (31), A16 (38) | R13 | 제목과 그룹 행을 `N-drug evaluation panel`로 바꿨습니다. |
| A10 (32) | R03 | Fail 라벨을 `Fail (P@5 NI, NDCG@5 vs B1)`로 바꿨고, 노트를 CI 기준 판정 표현으로 수정했습니다. |

## 미반영 또는 부분 반영

- **R12:** `Five measured anchors per LICOB donor`를 한 줄에 넣으려면 상자 폭이 부족했습니다. 글자를 줄이지 않고 구절 경계(`Five measured anchors / per LICOB donor`)에서 나눴습니다. `No target RNA`는 별도 줄입니다.
- **R13:** `Scored drugs`라는 용어는 요청서대로 유지했습니다. 보충 문장은 A3 대신 7번 Missing 상자와 노트에 한 번 넣었습니다.
- **R15 (12번):** 약어 줄(per-drug ρ 정의, marginal CI, K)은 행 라벨과 겹치지 않는 정보라서 유지했습니다.
- **R14:** Family C 관련 설명은 넣지 않았습니다(요청서 판단).
- **한국어(KO) 덱:** 이번 수정을 반영하지 않았습니다.

## 검증

- 수치는 v26 SI(`PaperA_Supplementary_Information.tex`)와 source data로 대조했습니다.
  - Table S6: −0.0107 [−0.0210, −0.0005], +0.0033 [−0.0002, +0.0071]
  - Table S8 note: transfer base B0
  - `Figure_S2_Fixed_Families.tsv`: Family A per-drug ρ 0.5219, NDCG@5 0.9570, 모두 네 family 중 최고
- 새 분석과 값 변경은 없습니다.
- `validate.py` 통과, 내부 링크 45개 중 불일치 0개입니다.
- Carlito 기준 줄바꿈 검사에서 새 widow는 없습니다. 남은 경고는 7번 표의 의도적 줄바꿈 하나입니다.
- LibreOffice PDF로 변경 슬라이드(3, 5, 6, 7, 10–14, 16–19, A6, A9, A10)를 렌더해 잘림·겹침을 확인했습니다.
- Microsoft PowerPoint와 프로젝터 표시는 확인하지 못했습니다.

## 추가 수정 (2026-12-17)

- 7번: 하단의 응답 값 역할 줄(`Roles of the response values…` / `Held-out scored-drug responses…`)을 삭제했습니다. 전처리 슬라이드의 범위를 벗어나고, "training folds = labels"는 학습 샘플의 anchor 반응도 입력이라는 점을 빠뜨려 부정확했기 때문입니다. 노트의 같은 설명도 삭제했습니다. 표본별로 측정된 반응만 채점한다는 내용은 Missing 상자에 남아 있습니다. 이로써 R09의 대상 문구는 화면에서 빠졌습니다.
- **새 4번 "How this study tests the question" 추가 → 본문 22장, 전체 45장.** 위쪽에서 3번의 두 한계를 이 연구의 대응과 연결했습니다(RNA만으로는 설명 안 되는 변동 → 측정 반응 5개를 입력에 추가 / 큰 패널은 세포·assay 부담 → 5개만 측정하고 적은 well 설계를 검증). 아래쪽 네 칸은 Data → Model → Analysis → What it shows이고, 마지막 칸의 각 항목은 결과 슬라이드 13, 14, 16–18, 19로 연결됩니다. 기존 4번부터는 번호가 하나씩 밀렸습니다. 위 표의 슬라이드 번호는 삽입 전 기준입니다(예: 기존 6번 → 현재 7번). 본문과 부록의 하드코딩된 슬라이드 참조와 링크는 모두 새 번호로 고쳤습니다.
- **"Goal 1/2"를 "Drug ranking / Sample ranking"으로 변경.** 두 기준은 연구 목표가 아니라 main question을 판단하는 두 가지 방법이기 때문입니다. 바뀐 곳은 다음과 같습니다.
  - 5번(기존 4번): 제목을 `What is predicted, and two ways to judge the predictions`로 바꾸고, `How we judge whether predictions improve` 머리말을 추가했습니다.
  - 2번 목차
  - 7번 4단계: `Drug ranking · NDCG@5, P@5` / `Sample ranking · per-drug ρ` / `Drug-specific · int. ρ`
  - 11번 표: 열 제목 `What is judged`
  - 20번: `Results depend on which ranking is judged`
  - 21번: `Assay design follows the intended use`
  - 관련 노트
- 검증: `validate.py` 통과, 내부 링크 50개 중 불일치 0개, 새 widow 없음. 2, 4, 5, 7, 11, 20, 21번의 렌더를 확인했습니다.
- **4번 간소화.** 한계↔대응 행과 상세 네 칸을 빼고 세 가지만 남겼습니다.
  - 세 칸: Data(Pan-cancer 2D 938 cell lines, 후향적, HCC는 탐색) → Predictor(Dual = baseline RNA + 측정 반응 5개) → Comparison(같은 held-out 샘플에서 anchor 유무 비교, RNA-only와 anchor 없는 같은 모델이 대조)
  - 그 아래 main question 한 줄
  - 질문과의 연결은 두 줄의 If → then: "Dual이 RNA alone과 anchor 없는 같은 모델보다 나으면 → 5개 반응이 예측을 개선", "샘플 전체 민감도 이동보다도 나으면 → 이득이 약물 특이적"
  - 검증: `validate.py` 통과, 링크 오류 0개, widow 없음
