# Project 1 · 공개 데이터 후보 비교

## 선정 기준

실제 보험 포트폴리오 자료인지, 무청구 계약의 노출량이 포함되는지, 청구 건수와 손해액을 일관되게 비교할 수 있는지, 청구 한 건의 손해액 분포를 확인할 수 있는지, 출처·배포본·이용 조건을 추적할 수 있는지를 기준으로 비교했다.

| 후보 | 분석 단위와 관측값 | 적합성과 한계 | 출처 |
| --- | --- | --- | --- |
| 프랑스 `freMTPL2freq`·`freMTPL2sev` | 계약 단위 노출량, 청구 건수와 위험요인. 청구 단위 손해액. `IDpol`로 결합 | **1순위.** 개별 청구의 심도 분포와 계약별 손해액을 함께 분석할 수 있고, 후속 모델링 문헌이 풍부하다. 배포본 차이와 계약별 청구 건수 불일치 점검이 필요하다. | [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/freMTPL.html), [OpenML 빈도 자료](https://www.openml.org/search?id=41214&sort=runs&type=data) |
| 프랑스 `freMTPLfreq`·`freMTPLsev` | 계약 413,169건, 청구 자료 16,181행. 계약 노출량과 위험변수, 개별 청구 손해액 제공 | **우선 대안.** 청구 단위 심도 분석이 가능하다. 문서 예시의 합계와 연결 행 수는 일치하며 계약별 일치도는 별도 검증이 필요하다. `freMTPL2`의 할인·할증 변수(`BonusMalus`)는 제공 항목에서 빠져 있다. | [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/freMTPL.html) |
| 벨기에 `beMTPL97` | 1997년 피보험자 163,212명. 노출량, 청구 건수, 손해액 합계와 담보 수준 제공 | 피보험자별 순보험료와 평균 심도 분석 가능. 개별 청구의 꼬리 분포는 계약 합계로부터 복원할 수 없다. 담보 범위가 섞여 있으며 손해액에는 지급액과 발생손해액이 혼재한다. | [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/beMTPL97.html) |
| 호주 `ausprivauto0405` | 2004~2005년 인수한 1년짜리 자동차 계약 67,856건. 노출량, 청구 건수, 계약별 지급 합계 제공 | 계약 한 테이블로 빈도 및 손해액 분석이 가능하다. 집단 평균 심도는 산출할 수 있으며, 개별 청구 손해액 분포는 관측할 수 없다. | [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/ausprivauto.html) |

## 배포 경로

1. **실제 수집 경로.** Recherche Data Gouv가 등록한 공식 `CASdatasets 1.2-0` 고정 소스에서 `freMTPL2freq`와 `freMTPL2sev`를 확보했다. 기관의 ZIP은 다운로드 시 HTTP 503을 반환해 연결된 소스에서 두 파일을 직접 받았다. 파일 경로, 체크섬 및 출처별 이용 조건을 기록했다. [기관 데이터 등록](https://doi.org/10.57745/P0KHAG), [확보한 데이터 설명](data-dictionary.md)
2. **비교 경로.** 현재 CASdatasets 문서 예시에는 빈도 677,991행, 심도 26,444행이 표시된다. OpenML 41214 v1의 품질 메타데이터에는 빈도 678,013행과 CC0가 표시된다. OpenML 심도 후보 41215의 파일과 이용 조건은 공식 메타데이터에서 직접 확인한 뒤 사용한다. 한 출처의 빈도 파일을 다른 출처의 심도 파일과 혼합하는 구성은 피한다. [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/freMTPL.html), [OpenML 41214](https://www.openml.org/search?id=41214&sort=runs&type=data), [OpenML 41215](https://www.openml.org/search?id=41215&type=data)
3. **대체 데이터.** `freMTPL2`의 적합성을 확인하기 어렵다면 청구 단위 심도를 제공하는 `freMTPLfreq`·`freMTPLsev`를 우선 검토한다. 국가나 담보를 바꾸는 경우 연구 범위를 다시 협의한다.

## 확보 후 확인할 항목

- 데이터 사전에 테이블별 행 단위, 열 이름과 자료형, 범주 코드, 노출량 단위, 보험금 통화와 금액 정의, 결측값 코드를 기록한다. 일부 손해액은 프랑스 IRSA-IDA 협약에 따른 정액일 수 있다. [CASdatasets 프랑스 자료 설명](https://github.com/dutangc/CASdatasets/blob/master/man-md/freMTPL2freq.md)
- 계약 키의 유일성과 청구의 계약 연결 여부를 검증하고, `ClaimNb`와 연결된 청구 행 수의 차이를 계약 수·노출량·손해액으로 집계한다. 알려진 불일치 패턴은 실제 선정 버전에서 재확인한다. [Wüthrich·Merz 부록 B](https://link.springer.com/chapter/10.1007/978-3-031-12409-9_13)
- 실제 판매 보험료, 보험금 최종 정산 여부, 사고·계약 날짜의 사용 가능성을 확인한다. 문서와 실제 파일에서 확인한 정보에 근거해 연구의 범위를 제한한다.
