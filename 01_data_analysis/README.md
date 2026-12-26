# Project 1 · 자동차보험 데이터 분석

Automobile Insurance Data Analysis

실제 자동차보험 자료로 보험가입 기간(Exposure), 청구 빈도(Claim Frequency), 청구 심도(Claim Severity), 위험집단별 관측 순보험료(Observed Pure Premium)를 분석한다. 탐색적 데이터 분석(EDA)과 통계적 비교를 바탕으로 독립 보고서를 작성한다. 예측 모형은 후속 프로젝트에서 구축한다.

## 연구 준비 문서

- [연구계획서](docs/research-plan.md) · 연구질문, 지표와 표본 정의, 분석 방법, 기술 스택, 완료 조건
- [데이터셋 비교](docs/dataset-review.md) · 공개 후보, 접근 경로, 자료 한계, 추천 배포본
- [확보한 데이터 설명](docs/data-dictionary.md) · 파일 버전, 변수 정의, 결합 기준
- [데이터 확보 및 표본 점검](reports/data-collection.md) · 확보한 표본 규모, 계약·청구 검증 결과, 위험집단별 청구 수
- [표본 충분성과 데이터 품질 검토](reports/data-quality-review.md) · 추정 정밀도, 분석용 데이터 준비, 노출량·대형 손해 민감도
- [1차 탐색 분석 기준](docs/eda-protocol.md) · 평가 표본 보관, 위험집단 정의, 지표와 추정 구간 계산
- [1차 탐색 분석 결과](reports/eda-first-results.md) · 전체 지표, 위험집단별 관찰 결과, 운전자 연령별 그래프
- [18–24세 층화 분석](reports/age-stratified-analysis.md) · 할인·할증·차량 연식별 연령군 비교, 직접 표준화와 대형 손해 민감도
- [선행연구](docs/literature-review.md) · 확인한 문헌과 분석에 반영할 내용
- [전체 진행 기록](../PROGRESS.md) · 작업 상태와 연구 결정

## 산출물 위치

| 폴더 | 용도 |
| --- | --- |
| `data/raw/` | 출처에서 확보한 원자료 |
| `data/processed/` | 정제·결합한 분석용 데이터 |
| `src/` | 데이터 취득, 검증, 전처리, 분석 실행 코드 |
| `outputs/tables/` | 품질 점검과 분석 결과의 집계 표 |
| `outputs/figures/` | 분석 그림과 보고서용 그래프 |
| `reports/` | 최종 보고서와 포트폴리오 요약 |

## 데이터 수집부터 1차 탐색 분석까지 재현

작업 폴더 루트에서 Python 3.11과 PowerShell을 사용한다. 원자료가 있으면 수집 스크립트는 기존 파일의 출처 일치 여부를 검증하고, 파일이 없으면 고정된 CASdatasets 소스 리비전에서 내려받는다.

```powershell
python -m venv 01_data_analysis/.venv
& '01_data_analysis/.venv/Scripts/python.exe' -m pip install -r 01_data_analysis/requirements-data.txt
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/fetch_data.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/audit_sample.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/prepare_data.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/review_data_quality.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/analyze_eda.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/plot_eda.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/analyze_age_strata.py
& '01_data_analysis/.venv/Scripts/python.exe' 01_data_analysis/src/plot_age_strata.py
```

초기 점검 결과는 [원자료 정합성](outputs/tables/data_audit.json)과 [위험집단별 표본 규모](outputs/tables/sample_by_risk_group.csv)에 저장된다. `prepare_data.py`는 동일한 계약·청구를 분석용 Parquet으로 변환한다. 후속 검토는 [품질 프로파일](outputs/tables/data_quality_review.json), [집단별 정밀도](outputs/tables/risk_group_precision.csv), [민감도 결과](outputs/tables/data_quality_sensitivity.csv)를 생성한다.

1차 탐색 분석은 [위험집단별 요약표](outputs/tables/eda_risk_group_summary.csv), [표본 배정 기록](outputs/tables/eda_sample.json), [운전자 연령별 그래프](outputs/figures/driver_age_eda.png)를 생성한다.

18–24세 추가 분석은 [층화별 비교표](outputs/tables/age_stratified_comparison.csv), [대형 손해 민감도 표](outputs/tables/age_large_loss_sensitivity.csv), [층화 비교 그래프](outputs/figures/age_stratified_comparison.png), [대형 손해 민감도 그래프](outputs/figures/age_large_loss_sensitivity.png)를 생성한다.
