# Project 2 · 전통 계리 모형을 활용한 자동차보험 순보험료 산출

**[PDF 보고서 · 자동차보험 순보험료 산출과 대형손해 위험](output/pdf/actuarial-pricing-results.pdf)** · [상세 분석 기록](reports/credibility-pricing-results.md)

프랑스 자동차보험 계약 677,991건에서 빈도·심도 GLM과 35개 위험집단의 계리 요율을 계산했다. 개발 5겹 검증에서 고른 99.9백분위수 손해분리안은 고정 평가에서 상수 대비 편차가 17.11% 낮았고, 예측 손해액은 관측액보다 33.88% 낮았다. 손해분리안과 GLM의 차이에는 불확실성이 남았다.

| 확인할 내용 | 자료 |
| --- | --- |
| 목표와 방법 | [연구 계획](docs/project2-actuarial-plan.md) · [표본과 평가 산식](docs/baseline-protocol.md) · [데이터 사전](../01_data_analysis/docs/data-dictionary.md) |
| 기준 모형 | [GLM 결과와 위험요인 해석](reports/baseline-results.md) · [계수](outputs/baseline_coefficients.csv) · [빈도·심도 지표](outputs/baseline_metrics.csv) · [위험요인별 보정](outputs/holdout_calibration.csv) |
| 집단 요율 | [35개 집단 요율표](outputs/credibility/rate_table.csv) · [방법별 성능](outputs/credibility/comparison.csv) · [선택 기록](outputs/credibility/validation.json) |
| 추가 검증 | [검토 기록](reports/credibility-analysis-review.md) · [반복 검증](outputs/credibility/repeat_validation.csv) · [희소 집단](outputs/credibility/segment_metrics.csv) · [손해 분해](outputs/credibility/holdout_loss_layers.csv) |
| 지원서 | [이력서와 자기소개서용 요약](reports/credibility-career-summary.md) |

## 로컬 재실행

작업 폴더 루트에서 Windows PowerShell과 Python 3.11.4를 사용했다. 그림은 맑은 고딕을 사용한다. [Project 1 재현 절차](../01_data_analysis/reports/final-report.md)로 만든 다음 로컬 파일을 읽는다.

- `01_data_analysis/data/raw/`의 `freMTPL2freq.rda`와 `freMTPL2sev.rda`
- `01_data_analysis/data/processed/`의 `policies.parquet`, `claims.parquet`, `policy_split.parquet`
- `01_data_analysis/outputs/tables/`의 `eda_sample.json`과 `data_audit.json`

새 환경에서만 아래 설치 명령을 실행한다. [의존성 목록](requirements.txt)이 Project 1의 버전 목록도 포함한다.

```powershell
python -m venv 02_actuarial_modeling/.venv
& '02_actuarial_modeling/.venv/Scripts/python.exe' -m pip install --only-binary=:all: -r 02_actuarial_modeling/requirements.txt
```

기존 환경에서는 다음 한 줄로 전체 분석과 검산을 실행한다.

```powershell
& '.\02_actuarial_modeling\run_project2.ps1'
```

[실행 스크립트](run_project2.ps1)는 의존성 점검 후 `fit_baseline.py`, `run_credibility.py`, `plot_holdout.py`, `plot_credibility.py`, `review_credibility.py`와 [자동 검사](tests/test_project2.py)를 순서대로 실행한다. 중간 단계가 실패하면 멈춘다. Project 2의 표준 결과 파일 20개를 갱신한다. 입력 자료와 기존 표본 배정은 바꾸지 않는다.

## PDF 보고서 재생성

[보고서 생성 코드](src/render_report.py)는 검산한 표와 설정 파일을 읽어 A4 10쪽으로 구성한다. 5쪽에 35개 집단의 요율과 청구 건수, 6~9쪽에 선택 근거와 추가 검증 결과가 있다. 분석 결과가 달라지면 결론과 그래프 범위를 다시 확인한다.

Windows의 Noto Sans KR Regular·Bold와 Arial을 사용한다. 기존 분석 환경에서 PDF 생성용 ReportLab을 처음 한 번 설치한 뒤 작업 폴더 루트에서 실행한다.

```powershell
& '02_actuarial_modeling/.venv/Scripts/python.exe' -m pip install 'reportlab==4.4.9'
& '02_actuarial_modeling/.venv/Scripts/python.exe' 02_actuarial_modeling/src/render_report.py
```

## 새 계약의 순보험료 산출

CSV 또는 Parquet을 사용한다. `Exposure`는 연 단위의 유한한 양수다. `IDpol`이 있으면 결과에 보존한다. 출력의 `expected_pure_premium`은 연간 순보험료이고 `expected_loss`는 순보험료에 노출량을 곱한 계약기간 기대 손해액이다. 금액은 원자료 단위다.

| 방식 | 필요한 열 | 저장 모형 |
| --- | --- | --- |
| GLM | `DrivAge`, `VehAge`, `BonusMalus`, `Density`, `Exposure` | [모형과 구간](outputs/baseline_model.json) |
| 요율표 | `DrivAge`, `BonusMalus`, `Exposure` | [요율표](outputs/credibility/rate_table.csv)와 [같은 실행의 설정](outputs/credibility/validation.json) |

아래 예시는 추가 파일 준비 없이 실행할 수 있다. 예시 입력 경로를 실제 계약 파일 경로로 바꿔도 된다.

```powershell
$python = '02_actuarial_modeling/.venv/Scripts/python.exe'
$example = '02_actuarial_modeling/outputs/example_contract.csv'
@('IDpol,DrivAge,VehAge,BonusMalus,Density,Exposure', '1,22,2,50,80,0.5') | Set-Content -Encoding ascii -LiteralPath $example
& $python 02_actuarial_modeling/src/baseline_model.py --input $example --output 02_actuarial_modeling/outputs/example_glm.csv
& $python 02_actuarial_modeling/src/score_credibility.py --input $example --output 02_actuarial_modeling/outputs/example_rate.csv
```

기본 요율은 `limited_plus_excess_p999`다. 예시 계약은 연간 116.39, 반년 기대 손해액 58.20이다. 신뢰도 결합안을 적용하려면 두 번째 채점 명령 끝에 `--method credibility_plus_excess_p999`를 붙인다. 이 경우 연간 103.62다.

## 후속 비교용 파일

[GLM 예측](outputs/holdout_predictions.parquet)과 [요율별 예측](outputs/credibility/holdout_rate_predictions.parquet)에는 고정 평가 135,598계약만 들어 있다. `IDpol`로 일대일 연결하고 `Exposure`의 일치를 확인한다. 요율별 파일의 네 후보 열은 모두 계약-년당 값이다. 고정 평가 표본은 이미 결과를 확인했으므로 후속 후보의 선택과 튜닝에는 개발 표본만 사용한다.
