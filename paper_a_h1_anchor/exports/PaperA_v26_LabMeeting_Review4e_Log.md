# Paper A v26 Lab Meeting · Review4e 변경 내역

Review4d 통합 요청서 R01–R15를 44장 원본에 반영했다. 번호는 원본의 실제 슬라이드 순서다.

| 슬라이드 | 요청 ID | 반영 내용 |
|---|---|---|
| 3 | R04 | 세 열 카드 구조를 유지했다. 임상적 동기와 세포주·오가노이드의 후향적 검증을 화면과 노트에서 구분했다. |
| 5 | R05, R13 | 열 제목을 **Model inputs**로 수정했다. 약물 구조·표적을 유지하고, 노트에서 고정 라이브러리 정보와 표본 입력을 구분했다. 학습 자료는 관측 response profiles로 명시했다. |
| 6 | R01, R13 | Within-cohort CV에는 Pan-cancer와 HCC within-cohort만 연결했다. Reduced-well에는 고정 분할 및 적합된 predictor 재사용을 표시했다. Transfer는 LIMORE 학습, LICOB donor별 anchor 5개, LICOB 학습 donor 0명 및 target RNA 미사용을 별도 경로와 노트로 설명했다. |
| 7–8 | R09, R13 | 숨기는 대상을 held-out scored-drug responses로 명시했다. Anchor 입력과 학습 라벨의 역할을 구분했다. 고정 평가 패널과 사전 개발 과정에서의 데이터 노출 설명을 유지했다. |
| 9–10 | R02, R10 | B2의 선택된 base가 B0 또는 B1임을 표시했다. 약물 내 Spearman ρ는 예측·실측 표본 순위의 일치로 정의하고 Goal 열 여백을 넓혔다. |
| 11–12 | R13–R15 | 평가 패널과 marginal·paired CI 표기를 정리했다. A4 연결과 주 분석 0.5231을 유지하고, 고정 Family A의 점추정치 0.5219와 별도 비교라는 설명을 12번 노트에 넣었다. |
| 13–15 | R11, R13, R15 | 13번에 interaction ρ 향상과 평균 top-five recovery 약 0.07개 증가를 명시했다. 0–5 축, 층별 표본 조건, wells 단위와 판정 기준을 유지하고 반복 정의를 줄였다. |
| 16 | R03, R15 | CTRPv2 3×2의 Fail 아래 미충족 기준명을 표시했다. 노트에 P@5 하한 −0.0210과 margin −0.020, B1 대비 NDCG@5 하한 −0.0002와 superiority 기준을 명시했다. 네 자리 표기를 유지했다. |
| 17 | R06, R15 | 제목에서 재계산 단계에서 관찰된 감소를 설명했다. 점·연결선, 단계별 paired CI 및 76%·24%를 유지하고 환산 단계의 네 처리 요소를 함께 설명했다. |
| 18–19 | R02, R07, R12, R13, R15 | B2*는 선택된 base를 유지한 채 Dual의 다섯 anchor로 shift를 추정하는 사후 대조로 정의했다. 18번에 S14의 네 자리 CI, donor별 측정 anchor와 **No target RNA**를 별도 줄로 배치했다. 19번은 within-cohort에서 불확실한 지표와 비교군을 명시했다. |
| 20 | R08, R15 | Claim–Why it matters–Limitations 구조를 유지했다. 노트의 선행 연구 요약을 A22의 입력·적응·예측 대상 비교로 교체하고 중복을 줄였다. |
| 23·24·28·32·36–38 | R01–R03, R13–R15 | A1·A2·A15의 평가 패널 표기를 맞췄다. A6에 분석별 B0/B1을 표시하고 A14·A16에서 post hoc B2*와 locked B2를 분리했다. A10 노트에 두 CI 하한을 기록했다. A4와 A22도 본문·노트와 대조했다. |

## 추가하지 않은 변경

- 12번 본문에 Family A 순위를 추가하는 대신 A4 연결과 발표자 노트로 회수했다. 17번 점 그래프의 축과 오차막대는 원본 설계를 유지했다. 두 항목 모두 통합 요청서의 최종 판단을 따랐다.

## 검증

- v26 원고와 SI의 Methods 4.1–4.4, Supplementary Methods S1–S3, Fig. S2 및 Tables S6–S8·S14에 대조했다. 슬라이드에 표시한 정밀도와 설명만 수정했으며 새로운 분석은 수행하지 않았다.
- 수정 PPTX에서 LibreOffice Impress로 44페이지 PDF를 내보냈다. 변경 페이지의 화면과 주요 도식의 잘림·겹침·줄바꿈을 확인했다. PPTX 44장, 내부 링크 41개, 원본 내장 그림과 주요 그래프 도형의 일치를 확인했다.
- 별도 파일 S4·S5는 첨부에서 확인되지 않아 통합 요청서에 수록된 검토 결과를 기준으로 적용했다. Microsoft PowerPoint와 실제 발표용 프로젝터에서의 표시는 확인하지 못했다.
