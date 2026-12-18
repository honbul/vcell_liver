# Paper A v26 랩미팅 PPT — Review 4 반영 기록

- 작성일: 2026-12-14
- 대상: `PaperA_v26_LabMeeting_Review4_EN.pptx`, `PaperA_v26_LabMeeting_Review4_EN.pdf`
- 기준 파일: `PaperA_v26_LabMeeting_Methods_Revision_EN.pptx` (43장). 기준 파일은 수정하지 않았습니다.
- 구성: 본문 21장, 부록 구분 1장, A1–A22. 총 44장입니다. A1–A21의 번호와 위치는 그대로입니다.

## 공통

- 제목과 본문의 기본색을 짙은 중립색(테마 dk2 `2B3340`)으로 바꿨습니다. 그림과 도식 안의 의미 있는 색은 유지했습니다.
- forest plot 옆의 수치 라벨은 검정 굵은 글씨로 바꿨습니다. 유의 여부는 채운 점과 빈 점으로 구분합니다.
- 2번과 20번의 큰 독립 번호를 일반 목록 번호(1.–4.)로 바꿨습니다.
- 5–8번의 발표자 노트는 핵심 설명을 첫 단락에, 세부 구현을 뒤의 "Details" 단락에 두었습니다.

## 슬라이드별 변경

| 슬라이드 | 변경 |
|---|---|
| 2 | 01–04를 1.–4.로 바꿨습니다. 세부 항목은 한 줄씩으로 줄였습니다. |
| 3 | 제목과 겹치는 bullet을 삭제하고 [10]은 functional precision oncology 문장에 붙여 [10–14]로 표기했습니다. 강조문은 "We combine baseline RNA with responses to five drugs."로 바꿨습니다. 출처 줄에 A22 링크를 추가했습니다. |
| 4 | NDCG@5·Precision@5와 B2 설명을 화면에서 뺐습니다. 지표는 10번, B2는 9번에서 다룹니다. "Metrics: slide 10" 링크를 추가했습니다. 정의 세 개와 행·열 질문은 유지했습니다. |
| 5 | 전이 행의 Train을 "LIMORE reference / 0 LICOB training donors"로, Test를 "5 anchors per LICOB donor / no target RNA"로 바꿨습니다. |
| 6 | 하단 두 줄을 "Units stay cohort-specific, and every transformation is fitted on training data only (A2)." 한 줄로 줄였습니다. 나머지 조건은 노트와 출처 줄로 옮겼습니다. |
| 7 | 제목을 "Within-cohort evaluation"으로 바꿨습니다. 5 + 3 + 60 띠와 학습·평가 영역은 유지했습니다. |
| 8 | Stage 1을 Greedy selection과 Diversity-based selection 두 항목으로 줄였습니다. 하단 문장은 "We kept the fitted predictor and query panel fixed as the number of anchors changed."로 통합했습니다. 노트는 "outer training data로 선택하고 held-out samples로 채점"으로 고쳤습니다. 선택 빈도는 A3, 모델군은 A4로 나눠 안내합니다. |
| 9 | B2 입력을 "Base prediction + an offset estimated from five anchors"로 바꿨습니다. 4번에서 옮긴 B2의 목적 문장을 넣었습니다. |
| 10 | NDCG@5와 Precision@5를 별도 행으로 나눠 각각의 의미를 적었습니다. Interaction 행은 "B2 preserves its base model’s interaction ρ."입니다. CI 설명은 한 문장과 범례 두 칸으로 줄였습니다. |
| 11 | 제목을 "Performance across anchor budgets"로 바꿨습니다. 캡션에 범위(pan-cancer 2D, 3 screens, screen당 60 queries)를 넣었습니다. +0.00025는 그대로입니다. 노트의 "set in advance" 문장은 삭제했습니다. |
| 12 | 절대값 다섯 개를 나열한 줄을 Family A 문장(A4 링크)으로 바꿨습니다. 노트에는 0.5219와 0.5231이 다른 평가라는 점을 적었습니다. |
| 13 | 막대와 큰 숫자를 paired forest plot 두 개로 바꿨습니다. Interaction ρ는 +0.077 [+0.069, +0.086], Precision@5는 +0.014 [+0.008, +0.018]입니다. 패널마다 축이 따로 있습니다. 3.25/3.32 문장은 본문 크기로 두었습니다. 노트와 출처에 "base = B1, 9/9 folds"를 적었습니다. |
| 14 | Fig. 2b를 source data로 다시 그렸습니다(`PaperA_v26_LabMeeting_fig2b_talk.py`). 그림 내부의 긴 제목을 빼고 라벨을 키웠으며 20개 조직 행과 CI는 모두 유지했습니다. 큰 숫자는 요청서의 세 문장으로 바꿨고, 65/66은 노트로 옮겼습니다. |
| 15 | Fig. S1의 CTRPv2 패널만 크게 잘라 넣었습니다. 172 → 92 wells는 본문 크기 Bold로 바꿨습니다. 포함 범위는 "CTRPv2 271/622 and GDSC2 679/680 eligible lines"이고, 소제목은 "Criteria for the retrospective comparison"입니다. |
| 16 | 네 자리 수치를 유지했습니다. 하단 문장은 "Pass indicates that the well-saving and shortlist criteria were met. Per-drug ρ was evaluated separately."로 바꿨습니다. |
| 17 | 카드와 76/24 누적막대를 세 행의 paired forest plot으로 바꿨습니다. 각 행 아래에 출처(Table S7 post hoc / Table 2·S6)를 적었습니다. 제목은 "GDSC2 performance fell during response reconstruction"이고, 해석은 요청서의 두 문장입니다. |
| 18 | 제목을 "Per-drug ranking in HCC cohorts"로 바꿨습니다. 전이 상자에는 "Five anchors per LICOB donor, with no target RNA."와 "B4 (anchor kNN)"를 넣었습니다. 참조를 B2* → A14/Table S14, locked B2 → A16/Table S8로 나눴습니다. λsel = 0.12를 화면에 표시했습니다. |
| 19 | 전이 질문을 "How does the transfer model compare with anchor kNN in LICOB?"로 바꿨습니다. |
| 20 | 큰 번호를 목록 번호로 바꿨습니다. 1번 문구는 "Dual reached 0.523, with gains of 0.169 over B1 and 0.164 over the same predictor without anchors."입니다. |
| 21 | 회색 박스 네 개를 번호 목록으로 바꿨습니다. 순서는 Manuscript and target journal → Prospective validation → Independent samples → HCC follow-up이며, 노트도 같은 순서로 고쳤습니다. |
| 22 (부록 구분) | A18–A22 목차에 "related studies"를 추가했습니다. |
| A2 | 전이 스케일 문장(LIMORE activity area min–max [0, 1], LICOB 1 − AUC)을 추가했습니다. |
| A3 | K = 0, 1, 3, 5, 8로 표기했습니다. 기존 benchmark의 training-derived anchor pool과 query panel을 재사용했다는 문장을 넣었고, inner reserve 재구성 설명은 유지했습니다. 칸 안의 모호한 "(A8)"는 삭제했습니다. |
| A4 | 노트에 0.5219와 0.5231의 구분, Family C 결과는 표시된 세 조건에만 해당한다는 점을 추가했습니다. |
| A19 | "B2 cannot change"를 "B2 preserves its base model’s interaction ρ"로 고쳤습니다. |
| A22 (신규, 44번) | "Selected related studies and evaluation frameworks" 표 5행을 넣었습니다. 각주는 "Selected from Supplementary Table S1"이고, 3번으로 돌아가는 링크를 넣었습니다. 노트에 [15], [16], [18], [20], [21]의 서지정보를 적었습니다. |

## 수치 확인

다음 값은 `tables/source_data`와 원고 원본으로 확인했습니다.

- **Table S7 / Fig. 3cd source**
  - Full − Published: −0.0637 [−0.0754, −0.0520]
  - 3-dose − Published: −0.0836 [−0.0965, −0.0709]
- **Table 2 / S6:** 3-dose − Full: −0.0199 [−0.0302, −0.0092]
- **Table 1:** Interaction Dual − B2 +0.0773 [+0.0687, +0.0859]; Precision@5 +0.0135 [+0.0084, +0.0183]
- **Fig. 2b source**
  - 53개 층 모두 양수
  - CI > 0: 35개(CTRPv2 15/16, GDSC2 12/19, PRISM 8/18)
  - liver n = 19, 13, 12
- **A22 서지:** 원고 References 15, 16, 18, 20, 21

## 검증

- `validate.py` 통과
- 내부 링크 38개, 표시 번호와 실제 목적지 불일치 0개
- LibreOffice 렌더로 44장을 확인했습니다. 남은 widow는 6번 표의 기존 한 칸(CTRPv2 · GDSC2 · PRISM20Q2)뿐입니다.

## 확인할 점

- 14번 Fig. 2b와 11번 Fig. 2a는 발표용으로 다시 그린 그림입니다. 외부에 쓰기 전에 원고 그림과 대조해 주세요.
- 15번의 사전 지정 여부는 기록이 확인되지 않아 "retrospective comparison"으로 표기했습니다.
- 한국어판(`..._Methods_Revision_KO.pptx`)에는 이번 수정이 아직 반영되지 않았습니다.
