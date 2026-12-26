# freMTPL2 데이터 설명

## 출처와 버전

프랑스 민간 보험사의 자동차 제3자 배상책임보험(MTPL) 데이터를 `CASdatasets` 1.2-0에서 확보했다. Recherche Data Gouv에 등록된 소스 리비전 `e51f30edc0b8dbfe096cad2d0967d42ce3707f63`의 `data/`에서 두 R 원본을 받았다. 기관 ZIP 직접 접속은 HTTP 503을 반환했다. 저장 전 GitHub 파일 크기와 Git blob ID를 대조했다. 기관 등록의 Etalab Open License 2.0 표기와 실제 취득한 소스 패키지의 GPL (≥ 2) 표기를 출처별로 기록한다. [기관 데이터 등록](https://doi.org/10.57745/P0KHAG), [고정 소스의 패키지 설명](https://github.com/dutangc/CASdatasets/blob/e51f30edc0b8dbfe096cad2d0967d42ce3707f63/DESCRIPTION)

| 원본 파일 | 크기 (바이트) | SHA-256 |
| --- | ---: | --- |
| `data/raw/freMTPL2freq.rda` | 9,323,324 | `61c079d31e76a4f09045326ccdbcab0180c32c90f7f42d7bb05192700797cb1f` |
| `data/raw/freMTPL2sev.rda` | 267,645 | `3bcf875b67ad23268698ad3e330365c4a4f41918e125f40d3a325786fa40e793` |

## 변수

`freMTPL2freq`는 계약당 한 행이고, `freMTPL2sev`는 청구 금액 기록당 한 행이다. 같은 계약에 청구 금액 기록이 여러 개 연결될 수 있다. [CASdatasets 자료 설명](https://dutangc.github.io/CASdatasets/reference/freMTPL.html)

| 테이블 | 변수 | 정의 |
| --- | --- | --- |
| 계약·청구 | `IDpol` | 두 파일의 연결에 사용하는 계약 식별자 |
| 계약 | `ClaimNb` | 계약의 관측 가입 기간 중 기록된 청구 건수 |
| 계약 | `Exposure` | 계약이 위험에 노출된 관측 기간. 단위는 계약-년 (Policy-years) |
| 계약 | `Area` | 주거 지역 밀도 범주. `A`는 농촌, `F`는 도심 |
| 계약 | `VehPower` | 차량 출력의 순서형 범주 |
| 계약 | `VehAge` | 차량 연식에 따른 경과 연수 |
| 계약 | `DrivAge` | 운전자 나이 |
| 계약 | `BonusMalus` | 할인·할증 지표. 100 미만은 할인, 100 초과는 할증 |
| 계약 | `VehBrand` | 익명화된 차량 브랜드 범주 |
| 계약 | `VehGas` | 디젤과 일반 연료를 구분하는 범주 |
| 계약 | `Density` | 거주 지역의 인구 밀도 (명/km²) |
| 계약 | `Region` | 프랑스 지역의 범주 코드 |
| 청구 | `ClaimAmount` | 관측 시점의 청구별 손해액. 공식 변수 설명에 통화 표기가 없고, 적용 문헌에서는 EUR로 보고한다. [단위 표기 사례](https://www.mdpi.com/2227-7390/14/10/1640) |

`ClaimAmount`에는 프랑스 보상 협약(IRSA-IDA)에 따른 정액 청구가 일부 포함될 수 있다. 관측 시점의 금액으로 해석한다. [CASdatasets 금액 설명](https://github.com/dutangc/CASdatasets/blob/master/man-md/freMTPL2freq.md), [Wüthrich·Merz 부록 B](https://link.springer.com/chapter/10.1007/978-3-031-12409-9_13)

## 결합 점검

청구 파일의 `IDpol`별 행 수를 계약 파일에 연결해 `ClaimNb`와 비교했다. 데이터 품질 요약에는 불일치 계약과 노출량, 연결할 수 없는 청구 행, 1년 초과 노출량, 0 이하 청구 금액을 기록한다. [데이터 품질 요약](../outputs/tables/data_audit.json)

## 분석용 Parquet의 추가 변수

`data/processed/policies.parquet`은 계약 677,991행, `data/processed/claims.parquet`은 청구 26,444행을 담는다. 원본 컬럼에 아래 변수를 추가했다.

| 테이블 | 변수 | 정의 |
| --- | --- | --- |
| 계약 | `LinkedClaimRows` | 청구 파일에서 연결된 행 수. 원본 `ClaimNb`와 계약마다 일치함을 검증했다. |
| 계약 | `ClaimAmountTotal` | 연결된 청구 손해액 합계. 청구가 0건인 계약의 값은 0이다. |
| 계약 | `QAExposureOverYear` | `Exposure`가 1년을 초과하면 참 |
| 계약 | `QAExposureLt30Days` | `Exposure`가 30/365년 미만이면 참 |
| 계약 | `DrivAgeBandBroad` | 운전자 연령을 `18-34`, `35-64`, `65+`로 묶은 탐색용 범주 |
| 청구 | `SourceClaimRow` | 원본 R 객체에서 1부터 세는 청구 행 번호 |
| 청구 | `QARepeatedIDAmount` | 같은 `IDpol`과 `ClaimAmount` 조합이 여러 행에 있으면 모두 참 |

`ClaimNb`, `LinkedClaimRows`, `ClaimAmount`, `ClaimAmountTotal`은 관측 결과 변수다. `QA` 변수는 품질 점검과 민감도 분석에 사용한다. 후속 예측 모형의 입력 변수는 가입 시점에 관측 가능한 계약 특성에서 정한다. [품질 검토 보고서](../reports/data-quality-review.md)
