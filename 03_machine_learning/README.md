# Project 3 · 머신러닝 기반 자동차보험 순보험료 예측

Machine Learning for Automobile Insurance Pricing

[최종 보고서 PDF](reports/ml-pricing-results.pdf) · [편집용 보고서](reports/ml-pricing-results.md) · [포트폴리오 요약](reports/ml-career-summary.md)

Project 1의 계약·청구 자료로 LightGBM과 신경망을 독립 학습한다. 8개 모형의 평가 예측을 저장한 다음 Project 2의 GLM과 손해분리 요율표를 같은 계약에서 비교한다.

## 로컬 실행

Windows PowerShell에서 이 폴더를 기준으로 실행한다. 환경을 처음 만들 때 Python 3.11과 [고정 패키지](requirements.txt)를 사용한다. 그림은 맑은 고딕을 사용한다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_project3.ps1
```

- [실행 스크립트](run_project3.ps1)는 자료 점검 → 두 모형 학습 → 개발 검증 및 예측 고정 → 평가와 비교 → 변수 분석 → 요약표와 그림 → 검증 순으로 실행하며 기존 계산 결과를 갱신한다.
- `.\run_project3.ps1 -Resume`은 입력 자료·학습 코드·패키지 명세의 해시가 같은 학습 파일을 재사용한다. 결과 검증만 하려면 `.\.venv\Scripts\python.exe src/verify.py`를 실행한다.
- 입력은 `../01_data_analysis/data/`의 원본과 가공 자료, 같은 프로젝트의 `outputs/tables/`이다. 고정 후 비교와 검증에는 `../02_actuarial_modeling/outputs/`가 필요하다.
- 검증 후 `.\.venv\Scripts\python.exe src/report_checks.py`를 실행하면 보고서에 쓰인 [무청구 계약과 대형 청구 집중 집단의 오차 분해](reports/report-breakdown.csv)를 재계산한다.
- PDF를 다시 만들 때만 ReportLab 4.4.9와 Pillow가 있는 Python에서 `python src/render_report.py`를 실행한다. 원고와 네 그림을 조판하므로 분석이 바뀌면 본문과 표의 수치를 먼저 대조한다.

## 새 계약 예측

```powershell
.\.venv\Scripts\python.exe src/predict.py policies.csv predictions.csv
.\.venv\Scripts\python.exe src/predict.py policies.parquet predictions.parquet --all
```

기본값은 개발 검증에서 선정한 대표 모형 두 개다. `--models lgb_bands_direct mlp_bands_split`처럼 모형 이름을 지정할 수도 있다. 입력에는 고유한 `IDpol`, 양수 `Exposure`와 [실험별 변수](docs/protocol.md)가 필요하다. 저장할 파일명은 새로 지정한다.

## 파일 안내

| 확인할 항목 | 파일 |
| --- | --- |
| 변수·학습·평가 규칙 | [실험 명세](docs/protocol.md) · [입력 검사](outputs/input_audit.json) |
| 설정과 선택 | [튜닝](outputs/inner_search.csv) · [학습 시간](outputs/training_log.csv) · [선정 기록](outputs/selection.json) |
| 예측과 모형 | [개발 검증](outputs/development_oof.parquet) · [고정 평가](outputs/holdout_predictions.parquet) · [계약별 비교](outputs/comparison_by_policy.parquet) · [모형](outputs/models/) |
| 성능과 차이 | [모형별 점수](outputs/model_comparison.csv) · [쌍별 차이 및 구간](outputs/paired_differences.csv) · [집단별 진단](outputs/group_diagnostics.csv) |
| 민감도와 해석 | [대형 청구](outputs/large_loss_stress.csv) · [할인·할증 제외](outputs/bonus_sensitivity.csv) · [초기값 변동](outputs/seed_dispersion.csv) · [변수 중요도](outputs/permutation_importance.csv) |
| 검증과 그림 | [검증 내역](outputs/validation.json) · [진단 그림](outputs/figures/) |
