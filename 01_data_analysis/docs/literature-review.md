# Project 1 · 선행연구 및 참고문헌

| 출처 | 확인한 내용 | 프로젝트에 반영할 항목 |
| --- | --- | --- |
| Werner, G. & Modlin, C. (2016). *Basic Ratemaking*, 5판. Casualty Actuarial Society. [원문](https://www.casact.org/sites/default/files/2021-03/5_Werner_Modlin.pdf) | 보험요율 산정의 기본 지표로 노출량, 빈도, 심도, 단위 노출량당 손해액을 정의한다. | Project 1의 관측 지표를 같은 분모 체계로 계산하고 요율 산정 목표와 관측 손해를 구분한다. |
| Noll, A., Salzmann, R. & Wüthrich, M. V. (2020). *Case Study: French Motor Third-Party Liability Claims*. SSRN 연구보고서. [원문](https://papers.ssrn.com/sol3/Delivery.cfm/SSRN_ID3548665_code769240.pdf?abstractid=3164764), [분석 코드](https://github.com/actuarial-data-science/Tutorials/blob/master/1%20-%20French%20Motor%20Third-Party%20Liability%20Claims/freMTPLfreq_glm.Rmd) | 프랑스 자료 사례에서 노출량과 빈도의 분포를 살피고 빈도 예측 모형을 비교한다. 공개 코드는 배포본과 청구 건수의 차이를 언급한다. | 노출량 분포, 짧은 가입 기간, 다빈도 계약을 우선 점검한다. 선행연구의 상한값은 민감도 비교 후보로 검토한다. |
| Wüthrich, M. V. & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and its Applications*, Appendix B. Springer. [부록](https://link.springer.com/chapter/10.1007/978-3-031-12409-9_13) | 프랑스 빈도·심도 파일의 청구 건수 불일치와 계약별 심도 자료 집계를 설명한다. | 원본 `ClaimNb`와 연결한 청구 건수를 모두 보존한다. 선정한 데이터 버전에서 실제 차이를 측정하고 채택 규칙이 결과를 얼마나 바꾸는지 보여준다. |
| Ohlsson, E. & Johansson, B. (2010). *Non-Life Insurance Pricing with Generalized Linear Models*. Springer. [저자 자료](https://staff.math.su.se/esbj/GLMbook/) | 손해보험 가격 산출의 기본 지표와 일반화 선형 모형(GLM)의 계리적 적용을 정리한다. | Project 1에서 산출한 빈도·심도 지표를 Project 2의 모형 목표와 연결한다. |
| Wilson, A. A., Nehme, A., Dhyani, A. & Mahbub, K. (2024). *A Comparison of Generalised Linear Modelling with Machine Learning Approaches for Predicting Loss Cost in Motor Insurance*. *Risks*, 12(4), 62. [논문](https://www.mdpi.com/2227-9091/12/4/62) | `freMTPL2`를 활용해 빈도·심도 기반 손해액을 모형화하고, 데이터 처리와 평가 절차를 제시한다. | 후속 모형 비교에서 동일 평가 표본을 사용하고 위험집단별 실제 대비 예측(Actual vs Expected)을 검토하는 데 참고한다. |

## 연구에서 보여줄 내용

Project 1은 데이터 배포본과 청구 연결의 차이를 수량화하고, 집단별 순보험료의 차이가 빈도와 심도 중 어디에서 주로 나타나는지 살핀다. 큰 손해나 짧은 노출량을 다루는 기준을 바꿨을 때 지표와 집단 간 비교가 얼마나 달라지는지 보고한다. 자료 품질, 효과 크기, 추정 불확실성을 함께 제시하는 것이 이 프로젝트의 포트폴리오 초점이다.
