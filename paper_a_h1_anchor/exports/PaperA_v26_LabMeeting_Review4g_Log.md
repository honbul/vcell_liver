# Paper A v26 Lab Meeting · Review4g 변경 내역

- 기준 파일: `PaperA_v26_LabMeeting_Review4f_EN.pptx` (45장, 그대로 보존)
- 적용 요청: `PaperA_v26_Review4f_Revision_Request.md` (M1–M3, R1–R2, O1–O3)
- 결과: `PaperA_v26_LabMeeting_Review4g_EN.pptx` / `.pdf` (45장, 슬라이드 순서·번호·링크 변경 없음)

| 요청 ID | 슬라이드 | 실제 변경 내용 | 적용 |
|---|---|---|---|
| M1 | 4 | 두 번째 조건문을 `If Dual also outperforms a sample-wide sensitivity control → anchors add information beyond overall sensitivity`로 바꿨습니다. 노트의 "the gain is drug-specific rather than a general sensitivity correction"은 `This comparison tests whether the anchors add information beyond a sample's overall sensitivity.`로 교체했습니다. | 반영 |
| R1 | 4 | Predictor 카드 보조 문구를 `Predicts responses to the remaining / drugs for each held-out sample`로 바꿨습니다. 노트도 "predicts that sample's responses to the remaining drugs"로 맞췄습니다. | 반영 |
| O1 | 4 | 3번과 겹치는 Question 줄을 `Principle: The model learns response patterns from reference screens and uses five measured responses (anchors) to predict the other responses.`로 대체했습니다(두 줄, 17pt). anchors 용어는 이 줄에서 연결했습니다. Predictor 카드는 글자를 줄여야 해서 그대로 두었습니다. 노트에도 같은 원리 문장을 넣었습니다. | 반영 |
| R2 | 7 | 2b 입력 상자를 `Baseline RNA + / measured anchor responses`로 바꿨습니다(고정 `5` 삭제). 노트의 해당 문장은 요청서 예시대로 교체했습니다(held-out 표본은 평가 중인 K의 anchor 반응을 제공하고, fitted predictor는 K = 0, 1, 3, 5, 8에서 고정되며, scored-drug 반응은 예측 중 숨겨진다). | 반영 |
| O2 | 7 | 상단 문구를 `Additional analyses`로 바꿨습니다. 점선 카드와 연결선 구분은 유지했습니다. Reduced-well 노트는 `It reconstructs the anchor responses under each reduced-well design.`로 교체했고, fitted predictors·fixed splits 재사용 설명은 유지했습니다. | 반영 |
| O3 | 12 | 그래프 아래의 색상 풀이 줄(Navy Dual … diamond B2 at K = 5)을 삭제했습니다. 세 screen, 60-drug panel, marginal CI 설명 줄과 K 정의는 유지했습니다. 생긴 공간은 그림 높이를 4.0 → 4.2로 되돌리는 데 썼습니다. | 반영 |
| M2 | 18 | 출처 줄의 `middle level = published − recompute step`을 삭제했습니다. 노트의 "The middle level is published minus the first step."은 `The middle point shows performance after full-curve recomputation.`로 교체했습니다. 점 그래프, 단계별 Δ·paired CI, 76%/24%, 출처는 유지했습니다. | 반영 |
| M3 | 33 (A10) | Gate/PASS 설명 블록을 y 6.05 → 6.22로 내려 표 하단선과 분리했습니다. 3pt 행의 Fail 라벨을 `Fail (P@5 NI, / NDCG@5 vs B1)` 두 줄로 줄여 행 높이도 원래대로 돌렸습니다. 글자 크기와 수치는 그대로입니다. | 반영 |

## 검증

- `validate.py` 통과, 내부 링크 45개 중 불일치 0개입니다.
- Carlito 기준 줄바꿈 검사에서 새 widow는 없습니다. 남은 경고는 8번 표의 의도적 줄바꿈 하나입니다.
- LibreOffice PDF로 4, 7, 12, 18, 33번을 확인했습니다. 33번의 표 하단선은 주석 글자를 관통하지 않습니다.
- 제거 대상 문구가 화면과 노트에 남아 있지 않은지 확인했습니다. 6번 입출력 슬라이드의 `5 measured anchor responses`는 주 분석(K=5) 설명이라 요청서대로 유지했습니다.
- 수치, Δ, CI, 표본 수, 판정은 바꾸지 않았습니다.
