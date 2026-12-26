# 자동차보험 데이터 분석 및 순보험료 예측

실제 자동차보험 계약과 보험금 청구 자료를 이용해 위험요인(Risk Factors)별 손해 경험을 분석한다. 탐색적 데이터 분석(EDA)을 먼저 완료하고, 같은 데이터의 전통 계리 모형과 머신러닝 모형을 순차적으로 구축해 성능을 비교한다. 예측 목표는 단위 노출량당 기대 손해액인 순보험료(Pure Premium)로 정의한다.

## 프로젝트 구성

| 폴더 | 주제 | 현재 상태 |
| --- | --- | --- |
| [01_data_analysis](01_data_analysis/README.md) | 자동차보험 데이터 분석 (Automobile Insurance Data Analysis) | [탐색 분석과 재현 검증 완료](01_data_analysis/reports/final-report.md) |
| [02_actuarial_modeling](02_actuarial_modeling/README.md) | 전통 계리 모형을 활용한 순보험료 산출 (Actuarial Modeling for Automobile Insurance Pricing) | [GLM·35개 집단 요율표와 검증 완료](02_actuarial_modeling/reports/credibility-pricing-results.md) |
| [03_machine_learning](03_machine_learning/README.md) | 머신러닝 기반 순보험료 예측 (Machine Learning for Automobile Insurance Pricing) | [8개 실험과 계리 모형 비교 완료](03_machine_learning/reports/ml-pricing-results.md) |

## 계획과 진행 기록

- [전체 계획](ROADMAP.md)에서 단계별 산출물, 완료 조건, 역할 분담을 확인한다.
- [진행 기록](PROGRESS.md)에서 완료한 작업, 확정된 결정, 다음 작업을 확인한다.
- [Project 1 연구계획서](01_data_analysis/docs/research-plan.md), [데이터 후보 비교](01_data_analysis/docs/dataset-review.md), [선행연구](01_data_analysis/docs/literature-review.md)에 초기 조사와 제안을 정리했다.
- [데이터 확보 및 표본 점검](01_data_analysis/reports/data-collection.md)에 실제 파일의 계약·청구 수와 위험집단별 표본 규모를 정리했다.
- [데이터 품질 검토](01_data_analysis/reports/data-quality-review.md)에 추정 정밀도, 이상치 점검과 민감도 결과를 정리했다.
- [1차 탐색 분석 결과](01_data_analysis/reports/eda-first-results.md)에서 위험집단 요약표와 운전자 연령별 그래프를 확인할 수 있다.
- [18–24세 층화 분석](01_data_analysis/reports/age-stratified-analysis.md)에 할인·할증·차량 연식별 비교와 대형 손해 민감도를 정리했다.
- [Project 2 최종 보고서](02_actuarial_modeling/reports/credibility-pricing-results.md)에서 요율 선택과 대형손해의 영향을, [검토 기록](02_actuarial_modeling/reports/credibility-analysis-review.md)에서 원자료 검산과 희소 집단 평가를 확인할 수 있다.

- [Project 3 최종 보고서 PDF](03_machine_learning/reports/ml-pricing-results.pdf)와 [포트폴리오 요약](03_machine_learning/reports/ml-career-summary.md)에서 머신러닝의 순보험료 예측 결과와 대형 청구의 영향을 확인할 수 있다.

각 프로젝트는 문서(`docs/`), 분석 코드(`src/`), 실행 산출물(`outputs/`), 보고서와 프로젝트 요약(`reports/`)을 해당 폴더에 저장한다. 원자료와 공통 분석용 데이터는 Project 1의 `data/`에서 관리하고 이후 프로젝트가 해당 데이터 버전을 참조한다.
