# Paper A v19 → 차기 개정본 | AI 원고 수정 통합 요청서

**작업 대상** · *Functional anchor measurements augment transcriptomic drug response prediction in retrospective cancer screens*. 검토 기준본은 `VC_Manuscript(1202).docx` (v19)입니다. 작업 저장소에 후속 수정본이 있으면 그 원본에서 아래 문구와 절을 찾아 이미 반영한 수정을 보존하세요.

**요청** · 아래 지시를 영어 원고 본문과 Supplementary Information에 직접 반영해 주세요. 가장 중요한 수정은 §4.1에서 **RNA 커널과 PCA가 갈라지는 지점**과 **LIMORE→LICOB 전이에서 어느 자료에 어떤 변환을 했는지**를 정확하게 쓰는 것입니다. 기존 수정 요청에 12월 8일 추가 피드백을 대조한 결과를 통합했습니다. 원고 편집과 기존 자료의 표적 재분석을 진행하세요. 구현과 원고가 다르면 최종 분석에 사용한 코드와 실행 기록을 기준으로 서술을 고치세요.

## 실행 순서

1. **기존 요청 반영 및 사실 정정(§1–8, §11).** 전처리·모델 설명을 고치고 B2 행, HCC 비교군, 공분산 prior, GDSC2 정규화, PDF 참조를 확인하세요. 이미 충분히 기술한 CTRPv2 포함률과 HCC 한계는 기존 문장을 활용하세요.
2. **재분석(§7–9).** 우선 보관된 예측에서 LICOB 누락 대비와 raw-curve의 동일 표본 K=0 대비를 복원하세요. 다음으로 같은 8개 후보 안에서 학습 선정 5개 대 무작위 5개를 outer fold에서 비교하고, RNA-only의 ridge 벌점 튜닝을 보조 분석으로 평가하세요. 원래 주 분석과 추가 분석은 표·캡션에서 구분하세요.
3. **별도 결정(§9–10).** 선택성 지표, 성장률·작용기전 분석, 전체 약물 라이브러리, 고정 임상 후보 패널 및 Beat AML은 이 문서에 적은 조건으로 판단하세요. 주 모델·평가 지표·PASS 기준을 결과에 맞춰 소급 교체하는 지시는 채택하지 않았습니다.

**검수 기준 자료** · 추가 의견은 `PaperA_v19_피드백_보고서.md`, 수치와 판본의 대조 기준은 `VC_Manuscript(1202).docx`, `PaperA_NatureComms_Typeset_v19.pdf`, `PaperA_Supplementary_Information_v19.pdf`입니다. 아래 수치는 이미 보고된 값이며, 앞으로 계산할 비교에는 새 결과 자리표시자를 채우지 마세요.

| 위치 | 작업 |
|---|---|
| §4.1, 보충방법 도입부 | RNA 출처·QC·결측을 한 표로 정리하고, RNA 두 경로 및 약물반응 변환을 바로잡으세요. |
| §4.2, S2, Fig. S2 | 네 모델의 비교 조건을 명시하고 Family D의 점수 보정 범위를 정정하세요. |
| §4.1, S3, Discussion 마지막 | 패널 재사용 설명을 확인하고 독립 표본에서 예측기를 전향 검증하는 절차를 한 문장으로 명시하세요. |
| Abstract, §2.3–2.4 | 후향적으로 관측한 성능과 설계에서 계산한 웰 수에 서로 맞는 표현을 쓰세요. |
| §2.2, §2.5, Discussion | HCC의 두 비교군과 두 예측 목표가 일관되게 읽히는지 확인하세요. |
| S3 Reproducibility Index | 두 평가 스크립트의 경로·커밋을 최종 실행 기록과 대조하세요. |

## 1. 전처리와 데이터셋 정합성

### 1.1 발현 입력과 QC를 재현할 수 있게 기록하세요

§4.1 본문에는 출발 자료, 공통 처리 순서, 평가 표본에 적용하는 방법을 짧게 쓰세요. 파일명·버전, 유전자 식별자·중복 처리, 비유한값 검사, 최종 유전자 수와 표본 집계 단위는 보충방법 도입부의 표 한 개에 모으세요. 출발점은 배포된 발현 행렬입니다. 원자료 제공자의 시퀀싱 QC와 이번 연구가 수행한 행렬 수준 검사를 각각 해당 주체에 귀속하세요.

| 자료 | 보충표에 반영할 근거 |
|---|---|
| CTRPv2·GDSC2·PRISM20Q2 | 세 스크린은 같은 DepMap Public 25Q3 기본 발현 행렬 `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, log₂(TPM+1)을 사용합니다. 모델별 기본 프로파일과 유일하게 대응하는 유전자 기호를 선택하고 표본 키 중복·비유한값을 확인합니다. LIMORE와 공통인 17,871개 유전자를 같은 순서로 맞춥니다. |
| LIMORE | GEO GSE97098의 `GSE97098_HCC81.genes.fpkm_table.log2.txt.gz`, log₂(FPKM+1)을 사용합니다. 단백질 코딩 유전자 중 기호가 있고 기호와 Ensembl ID가 각각 유일한 항목을 유지합니다. 표본 ID 일치, 유한값·비음수 여부를 검사한 뒤 공통 유전자 축으로 정렬합니다. |
| LICOB | 발현 입력은 DrugDis의 `omics_mrna_raw/LICOB.parquet`이고 약물반응은 Ji 등의 Supplementary Table S6에서 얻습니다. 65개 프로파일 × 23,121개 유전자의 배포 행렬에서 ID의 고유성과 유한값을 확인하고 참조 자료와 공통인 14,421개 유전자를 사용합니다. 분석에 포함된 오가노이드 모델은 43개, 평가 단위는 성인 공여자 38명입니다. 모델별 순위를 먼저 구한 뒤 같은 공여자의 순위 벡터를 평균합니다. |

**LICOB 발현 단위는 확인 후 기재하세요.** 해당 배포판의 단위를 특정할 수 없으면 배포본·파일명과 표본 내 순위 변환을 기재하고 완료 보고에 확인 범위를 한 줄 남기세요. [DepMap·LIMORE 등록 기록](https://github.com/honbul/vcell_liver/blob/37d4f29/reports/vc_build_v1/data_function/cross_receipt.json) · [LICOB 등록 기록](https://github.com/honbul/vcell_liver/blob/6f6d843/reports/vc_build_v1/v0plus/licob_wide_rna_inputs_receipt.json) · [최종 RNA 입력과 공여자 집계](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/prepare.py#L44-L84)

### 1.2 공통 순위 변환 뒤에 두 RNA 경로를 나누어 쓰세요

1. 표본별로 정렬한 유전자 수를 $G$, 표본 내 평균 동순위를 $R_{ig}$라 두고 $u_{ig}=(R_{ig}-0.5)/G-0.5$를 정의하세요. 같은 계통이나 공여자에 여러 프로파일이 있는 경우에는 이 단계 뒤에 집계합니다.
2. **RNA 커널**은 순위 벡터를 학습 표본의 유전자별 평균·표준편차로 표준화합니다. 표준편차 하한은 0.05이고 절단 범위는 [−8, 8]입니다. S1 직전의 해당 문장에 적용 대상이 RNA 커널임을 명시하세요.
3. **PCA**는 순위 벡터를 학습 평균으로 중심화한 행렬에서 별도로 계산합니다. 보충방법에 학습 Gram 행렬에서 축을 얻는 식, 같은 평균·축으로 평가 표본을 투영하는 식, 학습 성분 점수의 표준편차로 나누는 순서를 제시하세요. 유지 성분 수는 $r=\min(16,n_{\rm train}-1)$이며 남는 차원은 0으로 채웁니다. PCA는 해당 특징을 받는 모델 경로에 적용됩니다.
4. **배치와 결측**은 실제 처리 대상별로 설명하세요. 표본별 순위 변환은 평가 코호트 전체의 분포 추정 없이 적용할 수 있습니다. RNA 행렬의 비유한값 검사와 약물반응의 부분 관측은 별개입니다. 평가 표본에는 8개 후보 앵커 모두의 관측값과 15개 이상의 관측 쿼리가 필요합니다. 예측 시 제공하는 주 분석 앵커는 그중 5개이고, 모델 간 성능은 같은 표본의 같은 관측 쿼리에서 비교합니다.

§4.1의 영문 예시입니다. 구체적인 절단값과 투영식은 보충방법에 두세요.

> We ranked genes within each expression profile and averaged rank profiles from the same lineage or donor. The RNA kernel used gene-wise means and standard deviations estimated from training samples. For models using RNA principal components, we fitted PCA to the centered rank profiles and projected held-out profiles onto the training axes.

[RNA 커널 표준화](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/models.py#L90-L98) · [PCA 계산](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/data.py#L58-L71) · [두 경로의 호출](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/data.py#L117-L134)

### 1.3 반응값을 어느 단계에서 어떤 척도로 바꿨는지 쓰세요

- **코호트 내부 평가.** 값이 클수록 약물에 더 민감하도록 방향을 맞춥니다. CTRPv2는 원래 면적 단위의 음의 AUC, GDSC2와 PRISM은 원래 [0,1]인 AUC에 음수를 취한 값, LIMORE는 고유 Activity Area, LICOB는 음의 fitted AUC입니다. 범암 요약치는 스크린별로 계산한 성능 지표의 동일 가중 평균입니다.
- **LIMORE→LICOB 전이.** §4.1의 *“1−AUC aligned to the LIMORE scale”* 문장을 교체하세요. 최솟값과 최댓값은 LIMORE 학습 반응 행렬 전체에서 구합니다. LICOB 반응은 $1-\mathrm{AUC}$로 표현합니다. 예측 시 시험 공여자에서 측정한 앵커 5개를 제공하고, target 공여자나 target RNA로 모델을 학습하지 않았다는 기존 조건을 보존하세요.
- **Raw-curve 보정.** §4.3의 약물·fold별 affine calibration은 재구성한 앵커 반응을 같은 스크린의 공개 앵커 척도에 맞추는 절차입니다. 전체 농도 자료로 학습한 보정을 축소 다농도 설계에 그대로 적용한다는 설명은 이 절에 두세요.

> We oriented all response measures so that higher values indicated greater sensitivity. We evaluated each pan-cancer screen on its own response scale and averaged the three screen-level metrics with equal weight. For LIMORE-to-LICOB transfer, we min–max scaled the LIMORE training activity areas and expressed LICOB sensitivity as 1 − AUC.

[LIMORE 학습값 변환](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/tune.py#L25-L29) · [LICOB 전이값 생성](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/prepare.py#L108-L115)

## 2. 네 모델의 비교 조건과 Family D의 점수 보정

S2 첫머리의 네 모델 소개를 **모델 계열 / 입력과 RNA 사용 방식 / 학습법·손실 / 주요 탐색 변수**의 4행 표로 바꾸세요. 초기 후보값과 확장 범위는 이미 있는 상세 표를 참조하세요. 새 요약표의 행은 다음 내용을 기준으로 작성하세요.

| 계열 | 입력과 학습법 | 탐색 변수의 예 |
|---|---|---|
| A | 앵커 잔차·공분산 또는 커널을 이용한 empirical Bayes 및 kernel ridge. 해당 Dual 모델에서 RNA 기초 예측·커널 사용 | ridge, prior 가중치, 커널 폭 |
| B | 표본–약물별 앵커·마스크, 약물 특징, 기초 예측과 Dual용 RNA PC를 사용한 LightGBM 회귀·LambdaRank·혼합 모델 | objective, 학습률, 트리 크기, 혼합 비율 |
| C | 앵커 집합과 약물 표현, Dual용 RNA PC를 결합. AdamW로 반응 오차·상관·순위 손실 조합을 최적화 | 은닉 차원, attention head 수, 손실 가중치 |
| D | Out-of-fold EB 기초 점수와 B형 특징을 받아 LambdaRank가 상위 약물만 재순위화 | 상위 약물 수 $M$, 혼합 비율 |

개별 모델의 **학습 손실**은 표에, 네 계열의 **공통 선택 점수**인 NDCG@5 + λsel × per-drug ρ는 표 아래 한 문장에 쓰세요. 통상 가중치 0.06, LICOB 주 분석 0.12, LICOB의 사후 0.06 민감도 분석(Table S10)을 구분하세요.

**Fig. S2.** 동일 앵커·관측 쿼리 조건은 각 패널 내부에서 성립한다고 명시하세요. 범암과 LIMORE 패널은 Dual, LICOB 패널은 Anchor-only입니다. 영문 예시는 *“Within each panel and outer fold, all four model families used the same five anchor drugs and were evaluated on the same observed query responses.”*입니다.

**S2 Family D.** 수식 뒤의 *“applying continuous calibration to the Q−M lower-ranked drugs”*를 교체하세요. 적용 범위는 *“The reranker adjusts the top M drugs. The remaining drugs retain their first-stage scores.”*로 표현하면 됩니다. [앵커 순서 고정](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/freeze.py#L97-L119) · [Family D 보정 범위](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/boost.py#L158-L171)

## 3. Nested CV와 독립 검증

§4.1·S3의 기존 문장을 우선 활용하세요. 독자가 다음 순서를 복원할 수 있으면 충분합니다. 이번 평가에서는 선행 탐색에 사용한 outer split, fold별 후보 앵커 8개와 그에 대응하는 쿼리 패널을 재사용했습니다. 각 outer 후보 풀은 원래 해당 outer training 자료로 선택했습니다. 현재 inner split에서는 그 split의 학습 자료로 후보 풀을 다시 구성하고 정책과 모델을 선택했습니다. 최종 예측은 고정 후 채점했으며, 다섯 코호트와 outer split은 개발 과정에서 이미 검토했습니다. 전체 평가의 성격은 **retrospective**입니다.

Discussion 마지막의 전향 연구 문장에는 축소형 assay의 배치 재현성과 함께 **예측기 자체를 독립 표본에서 평가하는 방법**을 명시하세요. 예시입니다.

> A prospective study should fix the anchor panel, predictor and endpoints before evaluating an independently collected series of cell lines or organoids.

## 4. Raw-curve subsampling의 결과와 웰 절감 추정

Abstract와 §2.3에서 **보관된 데이터를 다시 채점해 얻은 성능**은 *met*, **후보 설계의 웰 수**는 *would require*, **기존 데이터에서 유지한 농도·반복**은 *retained*로 표현하세요. 42.6–58.1%는 shortlist 기준을 충족한 **다농도 설계**의 범위입니다. 비교 기준은 각 스크린의 전체 농도 설계이고, 예산은 앵커 5개와 표본별 대조 웰 12개입니다. 일부 설계에서 per-drug ρ가 낮아졌다는 결과도 함께 남기세요.

> **Abstract:** Retrospective subsampling identified multi-concentration designs that met the top-five ranking criteria and would require 42.6–58.1% fewer wells for anchor assays.
>
> **Results §2.3:** Both 92-well layouts met the shortlist criteria in the archived CTRPv2 data and would require 46.5% fewer wells per sample than the 172-well reference layout.

§2.4와 Fig. S3에서 CTRPv2의 포함 기준과 수치를 확인하세요. QC 후 16농도·2반복 자료가 완비된 271/622개(43.6%)를 평가했고 351개가 제외됐습니다. GDSC2 포함 수는 679/680개입니다. CTRPv2의 제외 표본은 측정된 특성 비교에는 들어가지만 축소 설계의 성능 평가에는 들어가지 않습니다. 이 설명과 독립 배치에서의 전향 검증 필요성은 기존 위치에서 한 번씩 전달하세요.

## 5. HCC 결론의 비교군과 지표

Fig. 2b의 간 조직 층은 범암 스크린 내부 분석입니다. §2.5의 LIMORE 50개 세포주와 LICOB 38명 공여자는 별도 HCC 코호트입니다. 이미 이 구분이 명확한 문장은 보존하고, Abstract·§2.5·Discussion의 요약에서 아래 비교가 서로 뒤섞이지 않는지 점검하세요. 수치는 검수용이며 요약 문단마다 재기재할 필요는 없습니다.

| 비교 | 검수할 결과 |
|---|---|
| Dual 대 RNA-only | 약물별 표본 민감도 순위는 두 HCC 코호트에서 개선됐습니다. 쌍체 Δρ는 LIMORE +0.0650, LICOB +0.2805입니다. 표본 안에서 상위 5개 약물을 찾는 성능의 개선은 두 코호트 모두 불확실합니다. |
| Dual 대 Anchor-only | RNA를 추가했을 때 LIMORE의 Precision@5가 +0.0480 향상됐습니다(95% CI +0.0080~+0.0880). LICOB에서는 네 지표의 쌍체 95% CI가 모두 0을 포함했습니다. |

주 분석 λsel = 0.12에서 관찰한 LICOB 평균 적중 수를 인용할 때는 조건을 붙이세요. 참조 표본 수, 구성, 약물 패널, assay와 모델 선택 조건은 함께 달라졌으므로 어느 하나를 차이의 원인으로 단정하기 어렵습니다. Fig. S4는 inner fitting 공여자 수를 바꾼 분석이며, 실제 환자 치료반응은 이 연구의 평가 대상에 포함되지 않았습니다. 이 설명이 이미 있는 경우에는 중복 문장을 더하지 마세요.

## 6. 재현성 색인

S3 Reproducibility Index에서 `src/nextgen_h1_v2/score.py`와 `src/followup_h1_e2/score.py`를 확인하세요. 이전 검토에서는 표에 적힌 `1912b5d`의 해당 경로가 열리지 않았고 `37d4f29`에서는 두 파일이 열렸습니다. **실행 기록·산출물 manifest·코드 체크섬으로 실제 사용 버전을 특정한 뒤** 표의 커밋·경로를 고치세요. 실제 실행 버전과 공개 열람 가능한 사본이 다르면 각각 어떻게 추적할 수 있는지 적으세요. 확인이 끝나지 않은 부분은 저자 확인 사항으로 남기세요. [주 분석 스크립트 사본](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/score.py) · [Raw-curve 스크립트 사본](https://github.com/honbul/vcell_liver/blob/37d4f29/src/followup_h1_e2/score.py)

## 7. 대조군과 공분산 prior를 검증하세요

**Table 1과 §2.1 — B2를 본문에서 읽을 수 있게 하세요.** B2는 다섯 앵커에서 한 표본의 전반적 민감도 이동량을 구해 모든 쿼리 약물에 적용하는 대조군입니다. 범암 per-drug ρ는 RNA-only B1 0.3544, B2 0.4729, Dual 0.5231입니다. Dual−B1은 +0.1687이고 B2−B1은 약 +0.1185입니다. Dual−B2는 원고의 비반올림 쌍체 계산으로 +0.0503 [95% CI +0.0411, +0.0596]입니다. **Table 1에 S2의 B2 행을 가져오고, §2.1의 기존 B2 문장을 아래처럼 교체**하는 것을 권합니다. Fig. 2a는 K에 따른 변화를 보여주므로 K=5의 B2 값 하나를 전 구간의 선처럼 그리지 마세요.

> A sample-wide shift derived from five anchor responses raised per-drug correlation from 0.3544 to 0.4729. Dual reached 0.5231, a paired gain of 0.0503 over the shift control (95% CI 0.0411–0.0596).

'약 70%'는 B1→B2 변화가 B1→Dual 관측 개선폭에서 차지하는 산술적 비율입니다. 분산 설명률·인과 기여율로 명명하지 마세요. 공개 코드에서 B2/B3는 Anchor-only의 약물 순서를 따르고 Dual은 다른 순서를 선택할 수 있습니다. **동일 K·쿼리·표본**과 **동일한 실제 앵커 다섯 약물**을 구별하세요. 아키텍처만의 기여를 주장하려면 동일 약물 순서의 B2를 별도로 짝지어 비교해야 합니다. Interaction ρ는 표본 평균과 약물 평균을 제거하고 남은 패턴을 평가하는 지표입니다. Dual이 두 단독 입력 모델보다 높아도 ‘초가법적 시너지’까지 검정한 것은 아닙니다. [대조군의 앵커 순서](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/predict.py#L42-L53)

**§2.5와 Table S8 — HCC의 약물별 순위와 interaction 결과를 함께 해석하세요.** 아래는 현행 Table S8의 쌍체 대비입니다. 차이와 구간의 방향을 대조하는 검수용이며 본문에는 필요한 한두 비교만 쓰세요.

| HCC 비교 | Δper-drug ρ [95% CI] | Δinteraction ρ [95% CI] |
|---|---|---|
| LIMORE, Dual−B1 | +0.0650 [+0.0142, +0.1176] | +0.0418 [−0.0170, +0.1033] |
| LIMORE, Dual−B2 | −0.0043 [−0.0731, +0.0569] | +0.1791 [+0.1027, +0.2482] |
| LICOB, Anchor-only−B2 | +0.0744 [−0.0093, +0.1649] | +0.1488 [+0.0527, +0.2453] |
| LIMORE→LICOB, Anchor-only−B2 | −0.0251 [−0.0749, +0.0287] | +0.1415 [+0.0836, +0.2026] |

LIMORE에서 B2/B3의 바탕 모델은 두 fold에서 B1, 한 fold에서 B0였습니다. 이 선택은 B2와 B1 대비가 답하는 질문이 다르다는 설명에 쓰세요. 이미 보고한 interaction ρ의 우위를 삭제할 근거로 쓰기에는 부족합니다. LICOB **Dual** 대 **B2, B3, Bsimple, N2**는 현행 S8에 없는 조합입니다. 기존 쌍체 결과 파일에서 먼저 찾고, 없으면 동결된 시험 예측·공여자 ID·관측 쿼리를 맞춘 다음 원래의 2,000회 paired donor bootstrap 및 fold 집계로 계산하세요. 점추정치와 95% CI를 함께 내고, 표의 ‘23 contrasts’ 등 개수와 캡션을 맞추세요. 예측이 보존되지 않은 조합은 가용 범위를 밝히세요.

**§4.2·S2·S10 — prior의 계산 경로와 표본 겹침을 구별해 감사하세요.**

1. 공개 구현에서 각 참조 스크린은 학습 약물값을 표준화하고, 두 약물이 함께 관측된 행에서 공분산을 계산합니다. 양의 준정부호 보정과 대각 스케일 정규화를 한 뒤 적격 스크린 행렬을 동일 가중 평균합니다. 약물당 유효 관측이 5개 이상인 약물이 적어도 2개 있는 등 코드의 적격 조건을 확인하세요. 보충방법에 해당 식, 쌍별 유효 관측 수, 지원되지 않는 약물·스크린 처리, prior가 없을 때의 단위행렬 대체를 **최종 실행 버전**과 맞춰 기재하세요. [공분산 계산](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/models.py#L24-L32) · [스크린별 prior 결합](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/models.py#L137-L151)
2. S10의 *Prior* 열에서 **선택된 기초 모델의 prior·α**와 **입력 특징에 고정 사용되는 EB 점수**를 구분하세요. 공개 구현에서 Family B 및 D의 재순위화 특징에는 `prior=pan, α=0.25`의 EB 점수가 포함됩니다. S10에서 `none`이라고 적은 fold도 해당 특징을 받을 수 있습니다. 실제 선택 family, 유효 prior의 출처, K 조건을 기록하고, 본문의 ‘4/12 folds’와 ‘LICOB Dual’이 어느 경로를 센 수치인지 확인하세요. 입력을 제공했다는 사실만으로 트리가 그 입력에 얼마나 의존했는지 단정하지 마세요. [고정 EB 특징](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/boost.py#L35-L46)
3. 주 분석 16개 outer task와 관련 inner split에서 **실제 prior 작성에 들어간 계통·공여자 ID**와 **평가 대상 ID**의 교집합을 저장하세요. 동일 세포주의 스크린 간 별칭을 매핑하고, 데이터 출처·fold·건수·미해결 ID를 남기세요. 필터 코드의 존재와 실제 실행 결과를 구분하세요. 겹침이 발견되면 해당 prior와 이를 사용한 적합·예측·표를 추적해 교정한 뒤 수정 전후 차이를 보고하세요. [준비 단계의 표본 제한](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/prepare.py#L118-L141) · [fold별 추가 제한](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_v2/data.py#L135-L144)
4. 기존 §1.1의 공여자별 **RNA 순위 평균**과 함께 **약물반응 집계**도 적으세요. 구현은 동일 계통·공여자 × 약물의 관측 반응을 산술평균한 뒤 패널에 맞게 재배열합니다. 이 두 평균의 대상과 적용 순서를 구분하세요. [관측 반응의 집계](https://github.com/honbul/vcell_liver/blob/37d4f29/src/nextgen_h1_anchor/prepare.py#L19-L21)

**RNA-only의 강도와 모델 선택.** 고정 B1의 ridge 벌점은 4.0입니다. Matched Dual K=0은 동일 적합 모델에서 앵커의 증분 가치를 묻습니다. RNA 단독 모델을 최적으로 튜닝했을 때도 우위가 유지되는지는 별개의 질문입니다. 새 학습을 하나 우선한다면 **동일 B1 커널을 유지하고 4.0을 포함하는 작은 사전 지정 λ 그리드만 inner CV에서 튜닝**하세요. RNA가 있는 코호트에서 동일 outer fold·관측 마스크·공통 선택 점수를 사용하고 고정 B1·튜닝 B1·matched K=0·Dual K=5를 쌍체 비교하세요. Ridge/ElasticNet/LightGBM을 모두 추가하는 작업은 이 결과가 제기하는 후속 질문으로 둡니다.

현행 LICOB의 λsel=0.12와 사후 0.06 재실행은 둘 다 보존하세요. 두 Dual fold의 선택이 바뀌므로 shortlist가 선택 점수에 민감했다는 해석은 타당합니다. LIMORE에서 고정 A의 ρ=0.5264, 고정 D=0.5263, nested 선택=0.4869라는 점추정치만으로 차이를 Family C 과적합에 귀속할 수 없습니다. 특정 원인을 서술하려면 선택된 family·fold별 예측과 **같은 평가 표본의 쌍체 차이**를 확인하세요. 기존 시험 결과를 본 뒤 A 고정·λ 통일을 원래 주 분석으로 소급하지 마세요.

## 8. Raw-curve 결과에서 실제 확인할 두 가지

**① 표의 PASS 기준은 유지하고, 같은 raw-curve 표본의 무앵커 모델과 직접 비교하세요.** GDSC2 17웰의 ΔPrecision@5=+0.0013 [−0.0043, +0.0066]은 적격 679개에서 B1과 비교한 값입니다. 보고서의 약 +0.0035는 본 분석 680개에서 K=0과 B1의 차이로 유도한 값입니다. 두 값을 빼면 raw-curve 분석에서의 쌍체 효과를 알 수 없습니다.

- 각 스크린·설계에서 raw-curve 적격 표본, fold, 관측 쿼리, 동결 예측기를 일치시켜 **Dual K=5−동일 예측기 K=0**의 ΔNDCG@5, ΔPrecision@5, Δper-drug ρ와 쌍체 CI를 S6에 추가하세요. 기존 raw 모듈의 동일 fold 가중치와 2,000회 클러스터 재표집을 사용하세요. 저장된 K=0가 재사용 가능한지 ID로 확인하고, 필요하면 동결 모델로 예측만 재생성하세요.
- K=0는 **추가 앵커 웰이 0개**입니다. B2는 앵커 5개가 들어가므로, 보조 비교 시 동일 비용에서 단순 보정으로 얻는 이득을 묻는 것으로 명명하세요. 범암에서 B1에 일정한 표본별 상수만 더하는 B2는 그 표본의 약물 순서를 보존하므로, 이 대조에서 특히 중요한 지표는 per-drug ρ입니다.
- 기존 gate는 재구성한 full 대비 NDCG@5·Precision@5 비열등성, 웰 절감, B0·B1 대비 NDCG@5 우월성을 평가합니다. PASS*는 shortlist 기준을 충족하면서 per-drug ρ가 감소한 설계입니다. 추가 비교는 사후 보완 지표로 표시하고 결과에 따라 원래 PASS를 재분류하지 마세요.

**② 생존율 정규화와 단일 농도 보정의 이유를 식으로 쓰세요.** GDSC2 코드에서 같은 플레이트·스캔·모델의 처리 웰 강도 I에 대해 V = clip[(I−평균 blank)/(평균 vehicle−평균 blank), 0, 1]입니다. 분모가 양수이고 vehicle(NC-1) ≥8, blank ≥4, Z′≥0.3인 경우입니다. 이 식과 기호를 §4.3에 넣으세요. 다농도는 log 농도에 대한 정규화 사다리꼴 −AUC를, 한 농도는 −viability를 생성합니다. 따라서 단일 농도만 학습 자료로 full-grid AUC 척도에 먼저 매핑한 뒤 모든 일정에 같은 full→native 보정을 적용합니다. [GDSC2 생존율 계산](https://github.com/honbul/vcell_liver/blob/37d4f29/src/vc_build/gdsc_raw_window.py#L80-L89) · [일정별 변환 순서](https://github.com/honbul/vcell_liver/blob/37d4f29/src/followup_h1_e2/forecast.py#L275-L290)

CTRPv2의 1농도 대 full ΔNDCG@5는 +0.0000 [−0.0017, +0.0019]이고 Δper-drug ρ는 −0.0258 [−0.0335, −0.0179]입니다. 1점은 통과하고 3점은 탈락했다는 사실만으로 1점이 3점 또는 16점보다 우월하다고 쓰지 마세요. 보정 영향이 결론을 좌우하면 원래 방법을 유지한 채, 각 일정에 같은 형태의 affine 모델을 **각각 학습 표본에서만** 적합한 민감도 비교를 수행할 수 있습니다. 직접 비교는 공통 표본·공통 평가 쿼리에서 하고 적합 실패 수도 보고하세요.

**GDSC2 하락의 분모.** Published-anchor → 재구성 full에서 −0.0637, 재구성 full → 3점에서 −0.0199, 전체에서 −0.0836입니다. 76.2%의 분모는 **published→3점의 전체 하락 0.0836**입니다. 약 42%는 동일 raw 부분집합에서 published의 B1 대비 이득 약 0.1519를 분모로 한 별도 비율입니다. 본문에는 기존 76.2%와 두 단계의 절대 차이면 충분합니다. 계산법의 기여를 더 분리하려면 같은 곡선·QC·농도 구간을 고정해 full-grid 추정량부터 한 가지씩 비교하고 쌍체 CI와 수렴률을 제시하세요. 원본 처리 정보를 복원할 수 없는 단계는 결합된 재구성 효과로 남기세요.

## 9. 추가 계산의 우선순위

| 순서 | 작업과 판단 기준 |
|---|---|
| 1. 저장 예측 우선 | §7의 LICOB 누락 대비와 §8의 raw K=0 비교를 먼저 완성하세요. 같은 자료·마스크·집계인지 확인한 결과도 남기세요. |
| 2. 선별한 앵커가 무작위보다 나은가 | 현 S4는 inner 진단입니다. 우선 범암에서 **각 outer fold의 동일 후보 8개 안에서** 고른 5개와 무작위 5개를 비교하세요. 선택 가능한 기준·반복 수(예: 20개 고정 시드)를 미리 정하고 seed별 최고 결과를 고르지 마세요. 남은 후보 3개도 쿼리에서 제외해 원래 Q8을 보존하세요. 정책마다 필요한 모델 적합·튜닝은 동일 규칙·예산으로 outer train 안에서 수행하고 동일 outer 표본·관측 쿼리에서 비교하세요. 시드 평균과 변동, 계통 단위 쌍체 불확실성을 구분하세요. 이 비교로 알 수 있는 범위는 **후보 8개 안에서의 선택 가치**입니다. |
| 3. 튜닝 RNA 대조군 | §7의 단일 튜닝 B1을 우선하세요. 고정 B1을 기준으로 보고한 기존 변화량은 추적 가능하게 유지하세요. |
| 4. 선택적 약물 순위 | 여력이 있으면 약물별 outer-training 평균·표준편차로 예측값과 관측값을 같은 방식으로 변환한 뒤, 관측 쿼리 안에서 **그 표본이 상대적으로 더 민감한 약물**의 top-five를 탐색하세요. 원래 NDCG의 비음수 relevance 정의와 tie·낮은 분산·마스크 규칙을 명시하세요. 상위 20% 반응군 AUROC는 약물별 학습 임계값으로 정의하고 두 클래스 수·평가 가능 약물·AUPRC와 실제 양성 비율도 보고하세요. 이는 *in vitro* 상대 반응이며 기존 절대 활성 shortlist를 다른 질문으로 바꾸는 사후 지표입니다. |
| 5. 증식·작용기전 | 배가시간 자료의 출처·세포주 매칭률·측정 조건부터 점검하세요. 같은 부분집합에서 원래 차이와 보정 후 차이를 비교하고, 보정계수·RNA 증식 점수를 학습 자료에서 정하세요. 증식 점수와 ABCB1 발현은 각각 대리지표·별도 탐색 공변량입니다. MOA 분석은 fold별 실제 5개 앵커와 각 쿼리가 표적·MOA를 공유하는지 정의하고, 다중표적·미상군·군별 약물과 표본 수를 보고하세요. 공유 표적이 없다는 결과만으로 새로운 생물학적 경로가 확인되지는 않습니다. |

상위 1–3은 이번 개정에서 실행 가치가 높은 순서입니다. 4–5는 데이터 지원과 재현 가능성을 확인한 뒤 선택하세요. 새 분석은 사후 분석임을 표시하고 무차이·음의 결과도 같은 기준으로 전달하세요. 새 분석이 기존 결론을 바꾸면 저자에게 효과크기와 불확실성을 제시하고 원고의 해당 주장도 조정하세요.

## 10. 연구 범위를 바꾸는 제안에 대한 판단

- **전체 라이브러리.** 기존 68개는 ≥80% coverage 등의 기준으로 만든 조밀한 패널이며 스크린별 구성도 다릅니다. 우선 총 등록 약물 수, 적격 약물 수, 표본당 관측 쿼리 수, 앵커 완비율을 구분하세요. 전체 등록 규모를 ‘5개로 1,400개를 검증’했다고 표현할 수 없습니다. 확대는 별도 분석으로 설계하고, 훈련 참조에 관측된 쿼리·동일 평가 support를 명시하세요.
- **고정 5약과 신규 해시.** 배포용 고정 패널은 목적에 맞는 실용적 확장입니다. 승인 상태, 조달, assay 조건, 여러 코호트에서의 측정 가능성을 확인하고 개발 참조에서 패널을 고정한 후 독립 자료에서 평가해야 합니다. FDA 승인 자체가 실험 적합성이나 예측 성능을 보증하지 않습니다. 전체 라이브러리 무작위 5개도 후보·쿼리 중복과 표본 탈락을 통제하는 별도 비교가 필요합니다. 신규 lineage-blocked hash는 내부 분할 민감도 검증으로 명명하세요.
- **Beat AML 2.0.** 이번 개정의 기본 실행 범위는 범암→HCC입니다. AML 편입은 별도 연구 결정으로 제안하세요. 공개된 전체 규모는 805명·942검체입니다. 연구팀은 RNA, 약물 AUC, 농도·반복별 normalized viability, QC와 임상정보를 제공합니다. 실제 검증 가능 수는 환자 ID·채취 시점·기존 앵커 5개·평가 쿼리·RNA의 교집합으로 계산해야 합니다. 후향적 AML 평가를 선택하면 기존 예측기를 동결해 옮기는 실험과 AML 안에서 재학습하는 실험을 구별하세요. 반복 채취 표본은 환자 단위로 묶고, 임상반응 검증에는 실제 투여약과 결과·시점 연결이 별도로 필요합니다. AML 곡선에서의 재분석과 HCC 3D 설계의 전향 검증 역시 별도 질문입니다. 저널 게재확률이나 예상 작업 기간은 과학적 실행 기준으로 사용하지 마세요. 보고서에 적힌 게재확률 5–70%는 이 원고를 대상으로 보정된 예측값이라는 근거가 없습니다. [원 연구](https://doi.org/10.1016/j.ccell.2022.07.002) · [공식 데이터와 ID 매핑](https://biodev.github.io/BeatAML2/)
- **기타 범위.** wet-lab, 다중오믹스, 신규 GNN·기반모델, 새로운 화학 골격 예측, 표본별 적응 앵커, 여러 외부 코호트 동시 도입은 이번 수정 요청의 작업 목록에 넣지 마세요. 이는 현재 연구 질문과 자원에 따른 우선순위입니다.

## 11. 그림·문장·투고 파일 마감

1. **Fig. 4b와 S9.** 세 약물 × 두 HCC 코호트의 비교는 *탐색적·다중검정 미보정*임을 명시하세요. 기본 편집안은 약물별 그림을 보충으로 옮기고 Fig. 4 본문에 코호트·비교군별 결과를 집중하는 것입니다. 본문에 남길 경우 6개 결과를 같이 보여주세요. LICOB lenvatinib은 Dual−B1 +0.349 [+0.035, +0.657]이지만 Dual−Anchor-only는 −0.002 [−0.252, +0.215]입니다. ‘RNA 효과 0’이라는 증거로 쓰지 마세요. LIMORE의 sorafenib −0.043, regorafenib −0.197은 Dual의 절대 ρ이며 Dual−B1 차이와는 다릅니다. 확증적 약물별 주장을 하려면 검정군과 다중비교 절차를 명시하세요. S5의 tivantinib은 이미 *putative MET*와 비표적 작용 각주가 있으므로 원출처와 대조해 표기의 강도만 확인하세요.
2. **참조와 제목.** v19 본문 PDF p.8의 ‘S115−19’는 DOCX의 Table S1 뒤에 참고문헌 15–19가 위첨자로 붙은 것입니다. 참고문헌은 선행연구를 설명하는 구절로 옮기고 보충표 인용은 분리하세요. PDF pp.9–10의 Methods 소제목은 무번호이므로 ‘Section 4.1/4.3’은 두 판본에서 같은 곳을 가리키는 절명 또는 링크로 고치세요. 보충 PDF S3의 ‘37–68’과 후속 DOCX의 ‘45–68’도 다릅니다. 최종 동결 Q8 목록에서 마스킹 전 45(전이), 60(범암·LIMORE), 68(LICOB)을 확인한 뒤 함께 재생성하세요. 본문의 내부 코드명은 평이한 방법 명칭으로 바꾸고 정확한 실행 식별자는 재현성 색인에 두세요. 제목·초록·결론은 가장 뚜렷한 약물별 표본 순위 개선을 앞세우되 후향적·in vitro라는 성격이 읽히게 하세요.
3. **공개 준비.** 저자·소속·교신·기여·이해충돌·연구비는 저자가 제공한 사실로 채우세요. 갱신한 주·보충 결과의 Source Data, 표·그림별 계산 파일, 코드 버전과 체크섬, Data/Code Availability 문구를 준비하세요. Nature Communications를 택할 때는 해당 단계의 Reporting Summary와 심사 접근 요건을 확인하세요. DOI·저장소 공개 상태·게재확률을 임의로 입력하지 마세요. 배포·DOI 발행은 연구팀의 실제 공개 일정과 권한에 맞추세요. [Nature Communications 투고 안내](https://www.nature.com/ncomms/submit/how-to-submit) · [Reporting Summary 등 양식](https://www.nature.com/ncomms/submit/resources)

## 12. 결과물과 완료 보고

갱신한 **원고와 보충자료**, 기존 투고 패키지가 생성하는 본문·보충 PDF, 실제 수행한 추가 비교의 수치표·스크립트와 재현성 색인을 반환하세요. 표·그림에 넣은 수치마다 코호트, 평가 단위·표본 수, K, 비교군, 집계 방식과 95% CI를 확인할 수 있어야 합니다. 추가 그림은 새로운 비교가 독자의 판단을 실제로 바꿀 때 사용하세요.

완료 답변은 아래 세 항목으로 작성하세요.

- **수정 위치와 결론.** 각 피드백에 대해 어느 절·표·그림을 바꿨고 어떤 결론이 유지되거나 달라졌는지 한 줄씩 적으세요.
- **재분석 결과.** 저장 예측 재집계, 동결 모델 재추론, 재학습을 구별하고 비교군·분모·쌍체 CI를 명시하세요. 수행할 수 없었던 경우에는 필요한 파일·식별자·권한을 구체적으로 적으세요.
- **최종 판본 점검.** DOCX와 본문·보충 PDF에서 수식, 표 열 너비, Fig. 4 및 S8/S9 인용, Q8 범위, 수치 반올림과 집계 단위가 일치하는지 확인하세요. 실행 버전과 LICOB 발현 단위처럼 근거가 남지 않은 사항은 저자 확인 목록에 남기세요.
