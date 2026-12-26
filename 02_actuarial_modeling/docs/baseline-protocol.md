# Project 2 · 첫 계리 기준 모형과 평가 기준

## 표본과 변수

Project 1의 `policies.parquet`, `claims.parquet`, `policy_split.parquet`을 이용한다. 탐색 표본 542,393계약을 적합에 사용하고, 고정 보관 표본 135,598계약을 평가에 사용한다. 계약 식별자로 청구 행을 계약과 같은 표본에 연결한다. 배정 파일이 Project 1에서 기록한 SHA-256과 일치하는지 확인한다. [Project 1의 표본 배정 기준](../../01_data_analysis/docs/eda-protocol.md)

설명변수에는 운전자 연령, 차량 연식, 할인·할증(Bonus–Malus), 인구 밀도의 기존 4개 구간 변수를 사용한다. 기준 범주는 각각 35–44세, 0–2년, 50 이하, 0–99명/km²다. 첫 기준 모형은 주효과를 더해 적합한다. 청구 건수와 손해액은 반응변수이며 가입 기간(Exposure)은 빈도 모형의 오프셋과 계약기간 기대 손해액 환산에 쓴다. 관측된 양수 청구와 노출량을 기본 모형에 반영한다.

## 모형과 순보험료

| 구성 | 모형 | 예측값 |
| --- | --- | --- |
| 청구 빈도 (Claim Frequency) | Poisson GLM, 로그 연결함수, `log(Exposure)` 오프셋 | 계약-년당 기대 청구 건수를 추정한다. 적합에는 설명변수 조합별 청구 건수와 노출량을 합산하고, 평가는 계약 단위에서 수행한다. 조합 내부의 예측 빈도가 같으므로 이 집계는 Poisson 계수 적합의 우도를 상수항 차이만큼 보존한다. |
| 청구 심도 (Claim Severity) | 양수 손해액에 Gamma GLM, 로그 연결함수 | 개별 청구 건당 기대 손해액을 추정한다. 같은 계약의 여러 청구는 적합 표본의 개별 청구 행으로 사용한다. |
| 순보험료 (Pure Premium) | 예측 빈도 × 예측 심도 | 계약-년당 기대 손해액이다. 여기에 해당 계약의 노출량을 곱하면 계약기간 기대 손해액(Expected Loss)이 된다. |
| 비교 모형 (Constant Benchmark) | 적합 표본의 `총 청구 건수 ÷ 총 노출량`과 `총 손해액 ÷ 총 청구 건수` | 모든 계약에 공통 빈도와 심도를 적용하고 노출량을 반영한다. |

금액은 Project 1과 동일한 원자료 단위로 보고한다. 순보험료는 관측 손해를 바탕으로 추정한 기대 손해액이다. [계리 가격 산출 참고문헌](../../01_data_analysis/docs/literature-review.md), [statsmodels GLM](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.html), [Gamma 분포](https://www.statsmodels.org/stable/generated/statsmodels.genmod.families.family.Gamma.html)

## 평가 기준

| 대상 | 주 평가 지표 | 보조 점검 |
| --- | --- | --- |
| 빈도 | 계약별 기대 청구 건수로 계산한 Poisson 편차 총합 ÷ 노출량 합계 | 전체 및 위험집단별 관측 청구 수 ÷ 기대 청구 수, 적합 표본의 계약 단위 Pearson 과산포 점검 |
| 심도 | 청구 단위 평균 Gamma 편차 | 청구당 MAE와 관측 손해액 ÷ 실제 발생 청구에 대한 기대 심도의 합계 |
| 순보험료 | 관측 손해액과 예측 순보험료의 노출량 가중 평균 Tweedie 편차, 지수 `p=1.5` | 계약별 절대 손해액 오차 합계 ÷ 노출량 합계, 전체 및 위험집단별 관측 손해액 ÷ 기대 손해액 |

편차와 평균 절대 오차(MAE)는 낮을수록 좋고, 관측 대비 예측 지표(O/E)는 1에 가까울수록 집계 수준에서 잘 맞는다. 심도 평가는 실제 청구에 부여된 예측 심도를 비교한다. 순보험료 평가는 무청구 계약까지 포함한 전체 표본에서 청구 빈도와 심도를 합성한 기대 손해액을 비교한다. Tweedie 지수는 모델 간 평가 지표를 통일하기 위해 사전에 1.5로 고정한다. [보험 순보험료 편차 계산 사례](https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html)

계약별 노출량을 `e`, 관측 손해액을 `L`, 예측 연간 순보험료를 `μ`로 쓴다. `y = L / e`이며 계약별 Tweedie 편차는 `4 × (√y − √μ)² / √μ`이다. 표본 지표는 `Σ(e × 편차) / Σe`이고 MAE는 `Σ|L − e × μ| / Σe`이다. 무청구도 포함한다. 전체 O/E는 `ΣL / Σ(e × μ)`이다. 실제 청구에 가중한 심도 O/E와 예측 청구 수로 가중한 순보험료 O/E는 분모가 다르므로 빈도 O/E와 심도 O/E를 곱해 전체 O/E를 구하지 않는다.

두 모형의 수렴, 예측값의 양수·유한성, 계약별 금액 항등식과 표본 정합성을 점검한다. 후속 분포·변수 선택과 모형 조정은 적합 표본 내부에서 검증한다. 보관 표본의 계리 평가 결과는 후속 비교를 위해 보존한다. `baseline_metrics.csv`의 development는 적합 자료 자체의 점수이고 `credibility/comparison.csv`의 internal_oof는 각 계약이 적합에서 빠졌을 때의 예측으로 구한 점수다.
