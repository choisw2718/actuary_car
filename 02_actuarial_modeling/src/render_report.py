"""Render a standalone Korean PDF from the verified Project 2 tables."""
import json
import os
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RATES = OUT / "credibility"
PDF = ROOT / "output/pdf/actuarial-pricing-results.pdf"
CONSTANT = "constant"
GLM = "poisson_gamma_glm"
RAW = "raw_experience"
FULL = "credibility_full_loss"
SPLIT = "limited_plus_excess_p999"
BLEND = "credibility_plus_excess_p999"
METHODS = {
    CONSTANT: "상수 모형",
    GLM: "빈도·심도 GLM",
    RAW: "원시 경험요율",
    FULL: "전체 손해 + 신뢰도",
    SPLIT: "손해분리",
    BLEND: "손해분리 + 신뢰도",
}
DEV = "tweedie_p1_5_deviance_per_policy_year"
MAE = "loss_mae_per_policy_year"
OE = "pure_premium_oe"
KEYS = ["driver_age", "bonus_malus"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


config = read_json(RATES / "validation.json")
audit = read_json(ROOT.parent / "01_data_analysis/outputs/tables/data_audit.json")
diagnostics = config["development_diagnostics"]
uncertainty = config["holdout_uncertainty"]
comparison = pd.read_csv(RATES / "comparison.csv").set_index(["sample", "method"])
internal = comparison.loc["internal_oof"]
holdout = comparison.loc["holdout"]
layers = pd.read_csv(RATES / "holdout_loss_layers.csv").set_index(KEYS)
portfolio = layers.loc[("all", "all")]
rates = pd.read_csv(RATES / "rate_table.csv").set_index(KEYS)
baseline = pd.read_csv(OUT / "baseline_metrics.csv").set_index(["sample", "model"])
influence = pd.read_csv(RATES / "holdout_influence.csv").set_index(["top_claims_subtracted", "method"])
stability = pd.read_csv(RATES / "rate_stability.csv")
sparse_cv = stability[stability.small_claim_group].pivot(index=KEYS, columns="method", values="fold_cv")
segments = pd.read_csv(RATES / "segment_metrics.csv").set_index(["segment", "sample", "method"])
repeats = pd.read_csv(RATES / "repeat_validation.csv")
scores = repeats[repeats.segment == "all"].pivot(index="seed", columns="method", values=DEV)
primary = config["primary_candidates"]
cap = diagnostics["p999"]["claim_amount_cap"]
excess_rate = diagnostics["p999"]["excess_rate"]
gain = 1 - holdout.loc[SPLIT, DEV] / holdout.loc[CONSTANT, DEV]
shortfall = 1 - portfolio.expected_loss / portfolio.actual_loss
excess_share = portfolio.excess_gap / portfolio.loss_gap


def check_edition():
    # The discussion refers to this analysis. Stop for editorial review if inputs change.
    if sha256((RATES / "rate_table.csv").read_bytes()).hexdigest() != config["rate_table_sha256"]:
        raise ValueError("Rate table does not match validation.json")
    if not (
        config["primary_rate_table"] == internal.loc[primary, DEV].idxmin() == SPLIT
        and (scores[primary].idxmin(axis=1) == SPLIT).all()
        and len(rates) == 35 and len(sparse_cv) == 6 and len(scores) == 5
        and (scores[SPLIT] < scores[GLM]).sum() == 4
        and audit["policy_rows"] == 677991 and audit["claim_rows"] == 26444
        and round(gain, 4) == 0.1711 and round(shortfall, 4) == 0.3388
        and round(excess_share, 4) == 0.9732
        and round(segments.loc[("sparse", "internal_oof", SPLIT), DEV], 2) == 80.92
        and round(segments.loc[("sparse", "internal_oof", BLEND), DEV], 2) == 83.83
    ):
        raise ValueError("The data edition has changed. Recheck narrative and graphic scales.")


W, H = A4
LEFT, RIGHT = 43, W - 43
WIDTH = RIGHT - LEFT
INK, BODY, MUTED = "#102E46", "#233F50", "#536B79"
TEAL, DARK, AQUA = "#00796F", "#005B57", "#66DFCE"
ORANGE, RUST = "#F1A05D", "#A84518"
LINE, LIGHT, MINT = "#CFDDE1", "#F0F5F6", "#DDF3EE"
WHITE = "#FFFFFF"
BOOK = [
    "연구 요약", "자료와 검증 설계", "빈도·심도 기준 모형", "요율 산출 논리", "위험집단별 요율표",
    "모형 비교와 선택", "대형손해 진단", "신뢰도와 희소 집단", "불확실성과 민감도", "결론과 연구 범위",
]


def box(x, y, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H - y - height, width, height, stroke=0, fill=1)


def line(x, y, end_x, end_y, color=LINE, weight=0.6):
    pdf.setStrokeColor(HexColor(color))
    pdf.setLineWidth(weight)
    pdf.line(x, H - y, end_x, H - end_y)


def dot(x, y, radius, fill, edge=None):
    pdf.setFillColor(HexColor(fill))
    pdf.setStrokeColor(HexColor(edge or fill))
    pdf.setLineWidth(1.25)
    pdf.circle(x, H - y, radius, stroke=int(edge is not None), fill=1)


def text(x, y, value, size=10, font="KR", color=BODY, align="left", max_width=None):
    value = str(value)
    width = pdfmetrics.stringWidth(value, font, size)
    x -= {"left": 0, "center": width / 2, "right": width}[align]
    if x < LEFT - 1 or x + width > RIGHT + 1 or (max_width and width > max_width):
        raise ValueError(f"Page {pdf.getPageNumber()}, line too wide ({width:.1f} pt): {value}")
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(color))
    pdf.drawString(x, H - y, value)


def lines(y, copy, size=10.25, leading=17, color=BODY, x=LEFT, width=WIDTH):
    for row in copy:
        text(x, y, row, size, color=color, max_width=width)
        y += leading


def heading(y, label, note=""):
    text(LEFT, y, label, 13.2, "KB", INK)
    if note:
        text(RIGHT, y, note, 8.6, "KR", MUTED, "right")


def start(page, title="", intro=()):
    if pdf.getPageNumber() != page:
        raise ValueError("Page order must match the table of contents")
    pdf.bookmarkPage(f"p{page}")
    pdf.addOutlineEntry(f"{page:02d}   {BOOK[page - 1]}", f"p{page}")
    if page == 1:
        return
    text(LEFT, 36, "PROJECT  02     /     ACTUARIAL  PRICING", 8.3, "AB", TEAL)
    text(RIGHT, 36, BOOK[page - 1], 9, "KB", MUTED, "right")
    line(LEFT, 49, RIGHT, 49, INK, 0.8)
    text(LEFT, 89, title, 22.2, "KB", INK)
    lines(117, intro, 10.6, 17.5)


def end(source):
    line(LEFT, 786, RIGHT, 786)
    text(LEFT, 805, source, 8.1, "KR", MUTED, max_width=WIDTH - 61)
    text(RIGHT, 805, f"{pdf.getPageNumber():02d}   /   {len(BOOK)}", 9.2, "AB", INK, "right")
    pdf.showPage()


def table(top, headers, rows, widths, height=25, highlight=(), left_cols=(0,), size=9.45):
    scale = WIDTH / sum(widths)
    for index, row in enumerate([headers, *rows]):
        selected = index - 1 in highlight
        y = top + height * index
        if index == 0:
            fill, ink = INK, WHITE
        elif selected:
            fill, ink = MINT, DARK
        else:
            fill, ink = (LIGHT if index % 2 else WHITE), BODY
        box(LEFT, y, WIDTH, height, fill)
        x = LEFT
        for col, (entry, width) in enumerate(zip(row, widths, strict=True)):
            width *= scale
            left = col in left_cols
            font = "KB" if index == 0 or selected else "KR"
            text(x + 8 if left else x + width - 8, y + height / 2 + size * 0.35, entry,
                 size - 0.4 if index == 0 else size, font, ink,
                 "left" if left else "right", width - 14)
            x += width
    bottom = top + height * (1 + len(rows))
    line(LEFT, bottom, RIGHT, bottom)


def takeaway(y, title, copy):
    height = 43 + 16 * len(copy)
    box(LEFT, y, WIDTH, height, LIGHT)
    box(LEFT, y, 3, height, TEAL)
    text(LEFT + 14, y + 21, title, 11.1, "KB", DARK)
    lines(y + 41, copy, 9.85, 16, x=LEFT + 14, width=WIDTH - 27)


def cover():
    start(1)
    box(0, 0, W, 255, INK)
    text(LEFT, 43, "PROJECT  02      /      ACTUARIAL  PRICING", 9.3, "AB", AQUA)
    text(RIGHT, 43, "freMTPL2     |     FRANCE", 9.3, "AB", WHITE, "right")
    line(LEFT, 60, RIGHT, 60, "#487184")
    text(LEFT, 116, "자동차보험 순보험료 산출과", 30.5, "KB", WHITE)
    text(LEFT, 159, "대형손해 위험", 30.5, "KB", WHITE)
    text(LEFT, 197, "소수의 대형 청구에 민감한 집단별 요율을 어떻게 추정하고 검증할까", 12, "KR", "#DBEBF1")
    text(LEFT, 229, "프랑스 자동차 배상책임보험   /   계약 677,991건   /   청구 26,444건", 10.1, "KB", AQUA)
    heading(294, "관측 순보험료와 손해분리안의 예측", "고정 평가 135,598계약  ·  계약-년당 원자료 금액")
    for x, color, name in [(LEFT + 68, TEAL, "상한 이내 손해"), (LEFT + 175, ORANGE, "상한 초과손해")]:
        box(x, 313, 9, 9, color)
        text(x + 14, 321, name, 8.8, "KR", MUTED)
    for i, (label, side) in enumerate([("관측", "actual"), ("예측", "expected")]):
        y = 339 + 49 * i
        limited = portfolio[f"{side}_limited"] / portfolio.exposure_years
        excess = portfolio[f"{side}_excess"] / portfolio.exposure_years
        x = LEFT + 68
        scale = (WIDTH - 136) / holdout.loc[SPLIT, "actual_pure_premium"]
        text(LEFT, y + 22, label, 11, "KB", INK)
        box(x, y, limited * scale, 34, TEAL)
        box(x + limited * scale, y, excess * scale, 34, ORANGE)
        text(x + 11, y + 22, f"{limited:.2f}", 11, "AB", WHITE)
        if i == 0:
            text(x + limited * scale + 10, y + 22, f"{excess:.2f}", 11, "AB", INK)
        else:
            text(x + (limited + excess / 2) * scale, y + 48, f"{excess:.2f}", 9, "AB", RUST, "center")
        text(x + (limited + excess) * scale + 10, y + 23, f"{limited + excess:.2f}", 15.2, "AB", INK)
    text(LEFT, 464, f"예측은 관측보다 {shortfall:.2%} 낮았다. 차액의 {excess_share:.2%}가 상한을 넘는 손해에서 발생했다.", 11.4, "KB", RUST)
    line(LEFT, 488, RIGHT, 488, INK, 0.85)
    notes = [
        ("요율 선택", "네 가지 집단 요율안을 5겹 교차검증했다. 청구액을 99.9백분위수에서 나누고",
         "초과분을 가입 기간에 비례해 배분한 방식의 검증 편차가 가장 낮았다."),
        ("예측 성능", f"고정 평가에서 손해분리안의 편차는 상수 모형보다 {gain:.2%} 낮았다. GLM과의 차이에 대한",
         "95% 구간은 0을 포함해 두 방법의 성능 순위를 확정하기 어려웠다."),
        ("신뢰도 효과", "청구가 드문 집단에서는 신뢰도 가중으로 요율 변동이 줄었다. 예측 편차가 커져",
         "최종 연구용 요율표에는 손해분리만 적용했다."),
    ]
    for i, (label, first, second) in enumerate(notes):
        y = 516 + i * 63
        text(LEFT, y, label, 10.9, "KB", TEAL)
        lines(y, [first, second], 10, 16, x=LEFT + 80, width=WIDTH - 80)
        line(LEFT, y + 35, RIGHT, y + 35)
    text(LEFT, 718, "본문 바로가기", 9, "KB", MUTED)
    for x, page, label in [(LEFT, 2, "자료와 설계"), (LEFT + 107, 3, "계리 모형"), (LEFT + 205, 5, "요율표"),
                           (LEFT + 287, 6, "성능 비교"), (LEFT + 382, 7, "손해 진단"), (RIGHT - 47, 10, "결론")]:
        text(x, 744, f"{page:02d}  {label}", 9.6, "KB", DARK)
        pdf.linkRect("", f"p{page}", (x, H - 750, min(x + 80, RIGHT), H - 730), thickness=0)
    end("자료  CASdatasets 1.2-0  ·  freMTPL2freq, freMTPL2sev    /    표시 금액은 반올림해 합계와 끝자리가 다를 수 있음")


def study_design():
    start(2, "가입 기간이 다른 계약을 어떻게 비교할까", [
        "같은 1건의 청구라도 3개월과 1년 동안 관측했을 때 연간 빈도가 다르다. 위험에 노출된 기간을",
        "계약-년(Exposure)으로 합산해 비교하고, 계약-년당 기대 손해액을 순보험료(Pure Premium)로 정의했다.",
    ])
    heading(174, "두 원본 파일의 연결과 표본 배정", "분할 단위  ·  계약 식별자 IDpol")
    lines(197, [
        "계약 파일에 개별 청구를 연결해 계약별 청구 수와 손해액을 합산했다. 연결되지 않은 청구와 청구 수가",
        f"일치하지 않는 계약은 각각 0건이었다. 무청구 {audit['policy_rows'] - audit['policies_with_linked_claims']:,}계약도 위험에 노출됐으므로 분모에 포함했다.",
    ])
    dev, test = internal.loc[SPLIT], holdout.loc[SPLIT]
    split_at = WIDTH * dev.contracts / audit["policy_rows"]
    box(LEFT, 235, split_at, 29, TEAL)
    box(LEFT + split_at, 235, WIDTH - split_at, 29, INK)
    text(LEFT + 10, 254, "개발  80%     /     542,393계약", 10, "KB", WHITE)
    text(RIGHT - 10, 254, "고정 평가  20%", 9.5, "KB", WHITE, "right")
    rows = []
    for name, sample in [("개발", dev), ("고정 평가", test)]:
        rows.append([name, f"{sample.exposure_years:,.2f}", f"{sample.claims:,.0f}",
                     f"{100 * sample.claims / sample.exposure_years:.2f}",
                     f"{sample.actual_loss / sample.claims:,.2f}", f"{sample.actual_pure_premium:.2f}"])
    table(279, ["표본", "노출량", "청구 수", "빈도¹", "평균 심도²", "관측 순보험료"], rows,
          [72, 104, 65, 67, 94, 107], 26)
    lines(375, [
        "¹ 빈도(Frequency)는 100계약-년당 청구 수다.    ² 심도(Severity)는 청구 한 건당 평균 손해액이다.",
        "관측 순보험료 = 총손해액 ÷ 총노출량 = 계약-년당 청구 빈도 × 평균 심도. 표의 수치는 반올림했다.",
    ], 8.9, 14, MUTED)
    heading(431, "검증할 계약의 결과를 요율 계산에서 배제했다")
    steps = [
        ("계약별 분리", "같은 계약의 청구가 양쪽에 섞이지 않도록 IDpol로 분할했다. 30일 미만·1년 초과",
         "계약과 반복 청구도 원자료대로 반영했다. 발생한 대형손해도 평가에 포함했다."),
        ("개발 5겹 검증", "개발 표본을 5등분하고 4개 부분에서만 상한, 보완 경험, 가중치와 GLM 계수를",
         "산출했다. 나머지 부분을 예측하는 과정을 반복해 각 계약을 한 번씩 평가했다."),
        ("선택 후 평가", "네 가지 집단 요율안 중 개발 검증 편차가 최소인 방식을 선택한 뒤 개발 전체로",
         "다시 산출했다. 135,598건의 고정 평가 표본에서 상수 모형 및 GLM과 비교했다."),
    ]
    for i, (label, first, second) in enumerate(steps):
        y = 462 + 59 * i
        text(LEFT, y, label, 10.3, "KB", TEAL)
        lines(y, [first, second], 10, 16, x=LEFT + 92, width=WIDTH - 92)
        line(LEFT, y + 34, RIGHT, y + 34)
    takeaway(649, "전체 청구 빈도는 비슷했지만 평균 심도는 달랐다", [
        f"평가 표본의 청구당 평균 손해액은 개발 표본보다 {test.actual_loss / test.claims / (dev.actual_loss / dev.claims) - 1:.1%} 높았다. "
        "이 차이가 대형 청구에 집중됐는지",
        "확인하기 위해 손해액을 상한 이내와 초과로 나눠 관측액과 예측액을 대조했다.",
        "청구의 발생 시점 정보가 제한돼 이 표본 간 차이를 시간에 따른 증가율로 해석하기는 어렵다.",
    ])
    end("자료  Project 1 원자료 대조 및 고정 배정 기록  ·  Project 2 표본별 집계   [1]")


def baseline_page():
    start(3, "청구가 잦은가, 한 건당 손해가 큰가", [
        "순보험료가 높은 이유를 구분하려고 청구 건수와 청구액을 따로 추정했다. 일반화선형모형(GLM)은",
        "다른 요인의 구간을 고정하고 각 위험요인의 상대적인 크기를 배율로 설명할 수 있다.",
    ])
    heading(173, "빈도와 심도를 곱해 연간 기대 손해액을 산출했다", "로그 연결함수  ·  주효과 모형")
    for i, (label, row1, row2) in enumerate([
        ("빈도  /  Poisson", "건수 자료에 포아송 분포를 쓰고 log(노출량)을 오프셋으로 넣었다. 가입 기간이",
         "두 배이면 같은 연간 빈도에서 기대 청구 건수도 두 배가 되도록 했다."),
        ("심도  /  Gamma", "양수이고 오른쪽 꼬리가 긴 개별 청구액에 감마 분포를 사용했다. 실제로 발생한",
         "청구마다 기대 심도를 예측해 청구 빈도에 따른 오차와 분리했다."),
    ]):
        y = 201 + i * 47
        text(LEFT, y, label, 10.2, "KB", TEAL)
        lines(y, [row1, row2], 9.85, 16, x=LEFT + 99, width=WIDTH - 99)
    heading(306, "다른 세 요인을 고정했을 때의 추정 배율", "각 행의 기준 구간 = 1.000")
    factors = pd.read_csv(OUT / "baseline_coefficients.csv").pivot(
        index="term", columns="component", values="multiplicative_factor")
    rows = []
    for label, term in [("운전자 연령   35-44세 → 18-24세", "driver_age=18-24"),
                        ("차량 연식   0-2년 → 16년 이상", "vehicle_age=16+"),
                        ("할인·할증   50 이하 → 100", "bonus_malus=100"),
                        ("인구 밀도   0-99 → 2,000명/km² 이상", "density=2000+")]:
        effect = factors.loc[term]
        rows.append([label, f"{effect.frequency:.3f}", f"{effect.severity:.3f}",
                     f"{effect.frequency * effect.severity:.3f}"])
    table(320, ["위험요인과 비교 구간", "빈도", "심도", "순보험료"], rows, [240, 82, 82, 105], 23.5)
    lines(455, ["18-24세의 배율은 주로 심도에서, 할인·할증 100의 배율은 주로 빈도에서 커졌다. 추정치는 조건부 관계다."],
          9.15, color=MUTED)
    heading(494, "연령대별 관측액은 예측에 얼마나 가까웠나", "고정 평가  ·  관측/예측 비율(O/E)")
    age_table = pd.read_csv(OUT / "holdout_calibration.csv")
    age_table = age_table[(age_table.model == GLM) & (age_table.factor == "driver_age")]
    text(LEFT, 524, "연령", 9, "KB", MUTED)
    for x, width, column, label, lo, hi, ticks in [
        (116, 144, "frequency_oe", "청구 건수", 0.85, 1.15, [0.85, 1, 1.15]),
        (336, 165, OE, "순보험료", 0, 5, [0, 1, 2, 3, 4, 5]),
    ]:
        def pos(value):
            return x + (value - lo) * width / (hi - lo)

        text(x, 514, label, 9.1, "KB", INK)
        for tick in ticks:
            line(pos(tick), 538, pos(tick), 668, TEAL if tick == 1 else LINE, 1 if tick == 1 else 0.5)
            text(pos(tick), 531, f"{tick:g}", 8.1, "AB", TEAL if tick == 1 else MUTED, "center")
        for i, item in enumerate(age_table.to_dict("records")):
            y = 546 + 19 * i
            if column == "frequency_oe":
                text(LEFT, y + 3.5, item["group"], 9.5, "KB", INK)
            value = item[column]
            color = RUST if value > 2 else INK
            line(pos(1), y, pos(value), y, ORANGE if value > 2 else "#81BDBA", 2.2)
            dot(pos(value), y, 3.45, color)
            text(x + width + 37, y + 3, f"{value:.3f}", 9.35, "AB", color, "right")
    constant, glm = baseline.loc[("holdout", CONSTANT)], baseline.loc[("holdout", GLM)]
    freq = "poisson_deviance_per_policy_year"
    sev = "mean_gamma_deviance"
    lines(691, [
        "O/E가 1보다 크면 관측값이 예측값보다 크다. 18-24세의 순보험료는 관측 2,518.57, 예측 508.81이었다.",
        "전체 청구 수는 5,250건으로 예측 5,314건과 가까웠지만 실제 청구의 심도 O/E는 1.540이었다.",
        f"상수 모형 대비 빈도 편차는 {constant[freq]:.4f}에서 {glm[freq]:.4f}로, 평균 심도 편차는 {constant[sev]:.4f}에서 {glm[sev]:.4f}로 줄었다.",
        "개발 계약의 포아송 Pearson 분산비는 1.82로, 청구 건수의 변동성이 모형 가정보다 컸다.",
    ], 9.75, 16.5)
    end("자료  GLM 계수표, 고정 평가 연령별 보정표 및 기준 모형 지표   [2]   ·   두 그래프의 가로축 범위가 다름")


def methods_page():
    start(4, "한 건의 대형 청구를 어느 집단이 부담할까", [
        "집단별 손해액을 그대로 요율에 반영하면 드문 고액 청구가 다음 요율을 크게 바꿀 수 있다.",
        "대형손해 비용을 집단 간에 나누는 방법과 소표본의 요율을 조정하는 방법을 별도로 검증했다.",
    ])
    heading(172, "네 가지 요율안으로 두 효과를 구분했다")
    table(188, ["후보", "어떤 경험을 반영했나", "비교 목적"], [
        ["원시 경험요율", "집단 손해액 ÷ 집단 노출량", "처리 전 기준"],
        ["전체 손해 + 신뢰도", "전체 손해 기준 집단 경험과 보완 경험의 가중평균", "신뢰도 효과"],
        ["손해분리", "집단 제한손해 요율 + 공통 초과손해 가산액", "대형손해 재배분 효과"],
        ["손해분리 + 신뢰도", "제한손해 요율에 신뢰도 적용 후 공통 가산액 추가", "두 기법의 결합 효과"],
    ], [116, 258, 135], 26, highlight=(2,), left_cols=(0, 1, 2), size=9.15)
    heading(352, "청구 한 건마다 상한을 적용하고 초과액은 공동 부담했다")
    lines(377, [
        "개발 청구액의 99.9백분위수를 주 상한으로 삼아 대부분의 청구액은 집단 경험에 남겼다. 상위 극소수",
        "청구에서 상한을 넘은 금액은 전체 노출량으로 나눴다. 99백분위수 상한을 적용한 결과도 비교했다.",
    ])
    box(LEFT, 412, WIDTH, 65, MINT)
    for i, (label, number) in enumerate([
        ("청구당 상한", f"{cap:,.2f}"), ("상한 초과 청구", f"{diagnostics['p999']['capped_claims']}건"),
        ("계약-년당 공통 가산액", f"{excess_rate:.2f}"),
    ]):
        center = LEFT + (i + 0.5) * WIDTH / 3
        text(center, 432, label, 9.1, "KB", DARK, "center")
        text(center, 460, number, 17, "KB", INK, "center")
        if i:
            line(center - WIDTH / 6, 423, center - WIDTH / 6, 466, "#ACD4C9")
    lines(498, [
        "제한손해(Limited Loss)는 청구액과 상한 중 작은 값이다. 나머지 초과손해(Excess Loss)는 전액 가산해",
        "개발 표본의 전체 평균 151.51을 유지했다. 개별 집단의 대형손해 위험이 같다는 가정은 한계로 남는다.",
    ], 9.95)
    heading(559, "청구가 드문 집단에 다른 연령대의 경험을 얼마나 반영할까")
    lines(584, [
        "제한변동 신뢰도(Limited-Fluctuation Credibility)는 노출량이 작은 집단의 경험에 낮은 가중치 Z를 준다.",
        "보완 경험은 할인·할증 구간이 같은 다른 연령대의 손해액을 해당 집단들의 노출량으로 나눈 값이다.",
        "다른 연령대는 할인·할증 수준을 공유하지만 위험 수준이 다르면 가중평균이 편향을 키울 수 있다.",
    ], 10)
    takeaway(645, "산출 예시    18-24세  ·  할인·할증 50 이하  ·  개발 청구 41건", [
        "관측 손해액 45,217.16을 노출량 423.98로 나누면 제한손해 요율은 106.65다. 보완 경험은 93.35다.",
        "손해분리안은 106.65에 공통 가산액 9.74를 더한 116.39다. 반년 계약의 기대 손해액은 58.20이다.",
        "결합안은 106.65에 4.02%, 93.35에 95.98%를 적용한 뒤 9.74를 더해 103.62가 된다.",
    ])
    end("자료  개발 표본 요율표와 추정 설정   [3, 4]   ·   모든 계산은 반올림 전 수치로 수행")


def rating_grid():
    start(5, "연령과 할인·할증별 연구용 순보험료", [
        "연령만으로 나누면 과거 사고 경험과 관련된 할인·할증 차이가 섞일 수 있다. 두 변수를 함께 나눠",
        "35개 집단의 요율과 그 근거가 된 청구 건수를 한눈에 비교했다. 각 칸은 개발 전체로 산출한 값이다.",
    ])
    heading(174, "손해분리안의 계약-년당 순보험료", "윗줄  연간 순보험료    /    아랫줄  개발 청구 수")
    ages, bonuses = [f["levels"] for f in config["rating_features"]]
    colors = ["#E8F3F4", "#C2E6DF", "#8AD1C2", "#207E7D", "#084958"]
    thresholds = [120, 200, 350, 700]
    x0 = LEFT + 70
    w = (WIDTH - 70) / len(bonuses)
    text(LEFT, 210, "연령 / 지수", 9.3, "KB", MUTED)
    for col, label in enumerate(["50 이하", "51-74", "75-99", "100", "101 이상"]):
        text(x0 + (col + 0.5) * w, 210, label, 10, "KB", INK, "center")
    for row, age in enumerate(ages):
        top = 221 + 49 * row
        text(LEFT, top + 28, "75세 이상" if age == "75+" else age + "세", 9.8, "KB", INK)
        for col, bonus in enumerate(bonuses):
            cell = rates.loc[(age, bonus)]
            value = cell.selected_pure_premium
            level = bisect_right(thresholds, value)
            left = x0 + col * w
            center = left + w / 2
            box(left + 1, top, w - 2, 47, colors[level])
            text(center, top + 21, f"{value:,.2f}", 12.2, "AB", WHITE if level >= 3 else INK, "center")
            text(center, top + 36, f"{int(cell.claims):,}건", 8.2, "KR", WHITE if level >= 3 else BODY, "center")
            if cell.claims < config["small_claim_count"]:
                dot(left + w - 8, top + 7, 3.1, ORANGE, INK)
    for i, (x, label) in enumerate(zip([LEFT, 136, 240, 348, 459],
                                        ["120 미만", "120~200 미만", "200~350 미만", "350~700 미만", "700 이상"])):
        box(x, 581, 11, 10, colors[i])
        text(x + 16, 590, label, 8.7, "KR", MUTED)
    dot(LEFT + 5, 611, 3.1, ORANGE, INK)
    text(LEFT + 16, 614, "청구 50건 미만인 6개 집단. 할인·할증 지수는 100 미만이면 할인, 100 초과이면 할증이다.", 9.1, "KR", MUTED)
    takeaway(643, "가장 높은 요율을 어떻게 읽어야 할까", [
        "65-74세·지수 101 이상에서 1,212.09로 가장 높았다. 청구가 27건이라 개별 손해액의 영향이 크다.",
        "같은 연령대의 지수 100은 청구가 5건이며 요율은 103.23이다. 인접한 두 집단의 격차에는",
        "표본 변동이 섞여 있다. 이 표를 실제 판매 요율에 적용하려면 시점과 표본을 바꾼 검증이 필요하다.",
    ])
    end("자료  개발 표본 542,393계약  ·  7개 운전자 연령 구간 × 5개 할인·할증 구간  ·  원자료 금액")


def model_comparison():
    start(6, "개발 표본의 예측 오차로 요율안을 선택했다", [
        "무청구 계약의 0과 양수 손해액을 함께 평가하고 가입 기간 차이를 반영하기 위해 노출량 가중 Tweedie",
        "편차를 주 지표로 정했다. 지수는 모든 방법에 1.5로 고정하고, 절대 오차와 총액 일치도도 살폈다.",
    ])
    heading(175, "여섯 가지 방식의 성능", "개발은 교차검증  ·  평가 지표는 같은 135,598계약 기준")
    rows = []
    for method, label in METHODS.items():
        result = holdout.loc[method]
        rows.append([label, f"{internal.loc[method, DEV]:.2f}", f"{result[DEV]:.2f}", f"{result[MAE]:.2f}",
                     f"{result.expected_pure_premium:.2f}", f"{result[OE]:.3f}"])
    table(190, ["방법", "개발 편차", "평가 편차", "평가 MAE", "예측 순보험료", "평가 O/E"],
          rows, [122, 77, 76, 76, 92, 66], 24, highlight=(4,))
    lines(375, [
        "위험집단 구분의 효과를 측정하려고 모든 계약에 개발 평균 순보험료를 적용한 상수 모형을 비교 기준으로 뒀다.",
        "편차와 평균 절대 오차(MAE)는 낮을수록 좋다. MAE는 계약별 손해액 절대 오차의 합을 총노출량으로 나눴다.",
        "O/E는 관측 총손해액 ÷ 예측 총손해액이다. 모든 지표는 대형 청구를 포함한 원래 손해액으로 계산했다.",
    ], 9.1, 14.5, MUTED)
    heading(434, "분할을 바꿔도 선택이 유지됐나", "5겹 검증을 다섯 가지 분할에서 반복  ·  편차가 낮을수록 유리")
    legend = [(SPLIT, TEAL, "손해분리"), (GLM, RUST, "GLM"), (RAW, INK, "원시 경험요율")]
    for i, (_, color, label) in enumerate(legend):
        x = LEFT + 95 + i * 104
        dot(x, 457, 3.7, color)
        text(x + 9, 460, label, 8.9, "KB", color)
    x0, width = LEFT + 95, WIDTH - 194

    def position(value):
        return x0 + (value - 78.18) / 0.34 * width

    for tick in [78.2, 78.3, 78.4, 78.5]:
        x = position(tick)
        line(x, 475, x, 594, LINE)
        text(x, 608, f"{tick:.1f}", 8.6, "AB", MUTED, "center")
    text(RIGHT, 460, "손해분리 - GLM", 8.9, "KB", MUTED, "right")
    for i, seed in enumerate([config["fold_seed"], *config["sensitivity_seeds"]]):
        y = 485 + 25 * i
        row = scores.loc[seed]
        text(LEFT, y + 3, "주 분할" if i == 0 else f"추가 분할 {i}", 9.3, "KB" if i == 0 else "KR", INK)
        line(position(min(row[GLM], row[SPLIT])), y, position(row[RAW]), y, "#B9CBCE", 1)
        for method, color, _ in legend:
            dot(position(row[method]), y, 3.85, color)
        text(RIGHT, y + 3, f"{row[SPLIT] - row[GLM]:+.4f}", 9.4, "AB", INK, "right")
    lines(629, ["주 분할로 선택을 마친 뒤 추가 분할로 민감도를 확인했다. 동일 자료를 반복 사용해 다섯 결과는 서로 의존한다."],
          8.95, color=MUTED)
    takeaway(651, "손해분리안은 네 요율 후보 중 다섯 분할에서 모두 1위였다", [
        "GLM보다 편차가 낮은 경우는 다섯 번 중 네 번이었다. 주 분할의 차이는 0.0262에 그쳤다.",
        "고정 평가에서 편차는 원시 경험요율, MAE는 GLM이 가장 낮았다. 사후 선택 편향을 피하기 위해",
        "평가 결과로 요율안을 바꾸지 않고, 방법 간 차이의 불확실성을 9쪽에서 점검했다.",
    ])
    end("자료  전체 성능 비교표 및 반복 검증 기록  ·  상수 모형과 GLM은 네 집단 요율안의 비교 기준")


def large_losses():
    start(7, "예측 부족액은 어느 손해에서 발생했나", [
        "운전자의 위험 수준에 따른 오차와 소수 대형 청구의 영향을 살폈다. 개발에서 정한 상한을 고정하고",
        "평가 표본의 관측 손해액과 기대 손해액을 같은 기준으로 분해했다. 5,250건 중 6건이 상한을 넘었다.",
    ])
    heading(172, "손해액 구간별 관측액과 예측액", "손해분리안  ·  고정 평가 총액")
    rows = []
    for label, layer in [("상한 이내", "limited"), ("상한 초과", "excess"), ("전체", "loss")]:
        rows.append([label, f"{portfolio[f'actual_{layer}']:,.2f}", f"{portfolio[f'expected_{layer}']:,.2f}",
                     f"{portfolio[f'{layer}_gap']:,.2f}", f"{portfolio[f'{layer}_oe']:.3f}"])
    table(188, ["구간", "관측액", "예측액", "관측 - 예측", "O/E"], rows, [81, 119, 119, 115, 75], 26, (2,))
    lines(312, [
        f"상한 이내 손해의 O/E는 1.015였지만 초과손해의 O/E는 8.768이었다. 전체 부족액 중 {excess_share:.2%}가",
        "초과분에서 발생했다. 아래에서는 가장 큰 청구가 이 차이와 방법별 순위에 미친 영향을 살폈다.",
    ], 10)
    heading(374, "가장 큰 청구 두 건이 총액과 모형 순위에 미친 영향", "관측액만 차감한 사후 진단")
    x0, width = 174, 293
    for t in [0, 0.5, 1, 1.5]:
        x = x0 + t / 1.65 * width
        line(x, 403, x, 501, INK if t == 1 else LINE, 0.7)
        text(x, 516, f"{t:g}", 8.8, "AB", MUTED, "center")
    text(RIGHT, 397, "손해분리 O/E", 8.6, "KB", MUTED, "right")
    groups = ["공식 결과  ·  전체", "최대 1건 차감", "상위 2건 차감"]
    details = []
    for i, name in enumerate(groups):
        obs = influence.loc[(i, SPLIT)]
        y = 411 + 34 * i
        text(LEFT, y + 10, name, 9.6, "KB" if i == 0 else "KR", INK)
        box(x0, y - 2, width * obs[OE] / 1.65, 16, TEAL if i == 0 else "#95C8C2")
        text(RIGHT, y + 10, f"{obs[OE]:.3f}", 11, "AB", TEAL if i == 0 else INK, "right")
        details.append([name, f"{obs.amount_subtracted:,.2f}"] +
                       [f"{influence.loc[(i, m), DEV]:.2f}" for m in [SPLIT, GLM, RAW]])
    line(x0 + width / 1.65, 403, x0 + width / 1.65, 501, INK, 0.95)
    table(532, ["관측액 처리", "차감액", "손해분리 편차", "GLM 편차", "원시 요율 편차"], details,
          [117, 108, 103, 82, 99], 23.5, (0,), size=9.2)
    cell = layers.loc[("18-24", "100")]
    takeaway(646, "상위 두 청구가 모두 18-24세·할인할증 100 집단에서 발생했다", [
        f"이 집단에서 {int(cell.claims)}건의 청구로 발생한 손해액은 {cell.actual_loss:,.2f}, 기대 손해액은 {cell.expected_loss:,.2f}였다.",
        f"이 차액은 전체 부족액의 {cell.loss_gap / portfolio.loss_gap:.2%}에 해당한다. 손해 구간별 비중과 집단별 비중은 서로 겹친다.",
        "계약·가입 기간·예측을 고정하고 두 청구액을 차감하면 GLM과 손해분리안의 편차 순위가 바뀐다.",
        "대형 청구도 예측 대상이므로 공식 평가는 전체 금액을 사용했다.",
    ])
    end("자료  고정 평가 집단별 손해액 분해와 상위 청구 영향도  ·  표의 합계는 반올림으로 끝자리 차이가 있을 수 있음")


def credibility():
    start(8, "요율이 덜 흔들리면 예측도 나아질까", [
        "희소 집단의 경험을 다른 연령대와 섞으면 한두 건의 청구에 덜 민감해진다. 대신 집단 고유의 위험까지",
        "희석될 수 있다. 표본 구성이 달라질 때의 요율 변동과 검증 계약에 대한 예측 오차를 따로 측정했다.",
    ])
    heading(173, "개발 전체에서 청구가 50건 미만인 6개 집단", "5회 적합 요율의 변동계수(CV)")
    x0, width = LEFT + 135, 235
    for i, (name, fill) in enumerate([("원시 경험요율", INK), ("손해분리 + 신뢰도", TEAL)]):
        x = x0 + i * 106
        dot(x, 195, 3.8, fill)
        text(x + 9, 198, name, 8.8, "KB", fill)
    text(LEFT, 219, "연령  /  할인·할증", 8.8, "KB", MUTED)
    text(RIGHT - 64, 219, "원시", 8.8, "KB", INK, "right")
    text(RIGHT, 219, "결합", 8.8, "KB", TEAL, "right")
    for tick in range(0, 41, 10):
        x = x0 + tick * width / 40
        line(x, 229, x, 358)
        text(x, 219, f"{tick}%", 8, "AB", MUTED, "center")
    for i, ((age, bonus), values) in enumerate(sparse_cv.iterrows()):
        y = 238 + i * 22
        a = "75세 이상" if age == "75+" else age + "세"
        b = {"<=50": "50 이하", "101+": "101 이상"}.get(bonus, bonus)
        text(LEFT, y + 3, f"{a}  /  {b}", 9.3)
        start_point, end_point = [x0 + width * values[method] / 0.4 for method in [BLEND, RAW]]
        line(start_point, y, end_point, y, "#98C3BF", 2)
        dot(start_point, y, 3.85, TEAL)
        dot(end_point, y, 3.85, INK)
        text(RIGHT - 64, y + 3, f"{values[RAW]:.2%}", 9.45, "AB", INK, "right")
        text(RIGHT, y + 3, f"{values[BLEND]:.2%}", 9.45, "AB", TEAL, "right")
    med = sparse_cv.median()
    lines(383, [
        f"CV 중앙값은 원시 {med[RAW]:.2%}, 손해분리 {med[SPLIT]:.2%}, 신뢰도 결합 {med[BLEND]:.2%}였다. CV는 집단별 5개 요율의 표본표준편차를",
        "평균으로 나눈 값이다. 5개 적합 표본은 일부 계약을 공유하므로 CV를 요율의 신뢰구간으로 쓸 수 없다.",
    ], 9.35, 15, MUTED)
    heading(436, "희소 집단에서 검증한 예측 오차", "손해분리와 신뢰도 결합안의 비교")
    rows = []
    for key, name in [("internal_oof", "개발 교차검증"), ("holdout", "고정 평가")]:
        for m, label in [(SPLIT, "손해분리"), (BLEND, "신뢰도 결합")]:
            row = segments.loc[("sparse", key, m)]
            rows.append([name, label, f"{row.contracts:,.0f}", f"{row.claims:,.0f}",
                         f"{row[DEV]:.2f}", f"{row[MAE]:.2f}", f"{row[OE]:.3f}"])
    table(450, ["표본", "요율안", "계약", "청구", "편차", "MAE", "O/E"], rows,
          [99, 93, 68, 54, 65, 70, 60], 23, (0, 2), left_cols=(0, 1))
    lines(585, [
        "개발 검증은 매번 적합에 쓴 4개 겹의 청구 수로 희소 집단을 정했다. 고정 평가는 개발 전체의 6개 집단을",
        "사용했다. 두 표본은 집단 구성이 달라 같은 표본 안에서 방법별 오차를 비교해야 한다.",
    ], 9.7, 16)
    takeaway(633, "신뢰도 가중으로 예측 편차가 커진 이유를 살펴봤다", [
        "희소 집단이 자기 경험에 준 가중치는 최대 4.02%였다. 65-74세·지수 100의 경우 청구가 5건으로,",
        "다른 연령대의 높은 손해를 반영하자 요율이 103.23에서 570.33으로 올랐다. 희소 집단 전체에서도",
        "결합안은 개발 검증 O/E가 0.797로 손해액을 과대예측했다. 고정 평가의 청구는 34건뿐이었다.",
    ])
    end("자료  개발 표본 5회 적합 요율, 희소 집단별 교차검증과 고정 평가 지표   [4]")


def sensitivity():
    start(9, "관측된 성능 차이는 얼마나 확실할까", [
        "같은 평가 계약을 복원추출해 모든 방법에 함께 적용했다. 이 쌍체 부트스트랩(Paired Bootstrap)을",
        "2,000번 반복해 손해분리안과 각 비교 방법의 편차 차이가 표본 구성에 따라 얼마나 변하는지 살폈다.",
    ])
    heading(174, "고정 평가의 편차 차이와 95% 구간", "손해분리안 - 비교 방법  ·  음수이면 손해분리안이 유리")
    x0, width = LEFT + 96, 233

    def position(value):
        return x0 + (value + 50) / 60 * width

    for tick in [-50, -40, -30, -20, -10, 0, 10]:
        x = position(tick)
        line(x, 207, x, 298, INK if tick == 0 else LINE, 0.95 if tick == 0 else 0.5)
        text(x, 312, str(tick), 8.2, "AB", MUTED, "center")
    text(RIGHT - 117, 198, "차이", 9, "KB", MUTED, "right")
    text(RIGHT, 198, "95% 구간", 9, "KB", MUTED, "right")
    for i, (method, name) in enumerate([(CONSTANT, "상수 모형"), (GLM, "빈도·심도 GLM"), (RAW, "원시 경험요율")]):
        low, high = uncertainty["deviance_difference_95"][f"{SPLIT}_minus_{method}"]
        estimate = holdout.loc[SPLIT, DEV] - holdout.loc[method, DEV]
        y = 221 + 32 * i
        color = TEAL if high < 0 else INK
        text(LEFT, y + 3, name, 9.4, "KB", INK)
        line(position(low), y, position(high), y, color, 1.65)
        for value in [low, high]:
            line(position(value), y - 4, position(value), y + 4, color, 1.35)
        dot(position(estimate), y, 4, color)
        text(RIGHT - 117, y + 3, f"{estimate:+.2f}", 9.7, "AB", color, "right")
        text(RIGHT, y + 3, f"[ {low:+.2f},  {high:+.2f} ]", 9.65, "AR", color, "right")
    lines(337, [
        "상수 모형과의 차이만 구간 전체가 0보다 작았다. 선택안 O/E의 95% 구간도 0.915~2.437로 넓었다.",
        "계수와 요율표를 고정해 얻은 구간이므로 재적합·방법 선택의 불확실성이나 미관측 대형손해는 반영하지 못한다.",
    ], 9.45, 16)
    heading(391, "손해 상한과 신뢰도 허용오차를 바꿔 본 결과", "개발 자료로 추정  ·  민감도 분석")
    rows = []
    for method, cap_label, tolerance, column in [
        (SPLIT, "99.9", "-", None), ("limited_plus_excess_p99", "99", "-", None),
        (BLEND + "_tol05", "99.9", "±5%", "p999_z_tol05"), (BLEND, "99.9", "±10%", "p999_z"),
        (BLEND + "_tol15", "99.9", "±15%", "p999_z_tol15"),
        ("credibility_plus_excess_p99", "99", "±10%", "p99_z"),
    ]:
        rows.append(["신뢰도 결합" if column else "손해분리", cap_label, tolerance,
                     f"{rates[column].median():.2%}" if column else "-",
                     f"{internal.loc[method, DEV]:.2f}", f"{holdout.loc[method, DEV]:.2f}"])
    table(407, ["방법", "상한 백분위수", "허용오차", "Z 중앙값", "개발 편차", "평가 편차"],
          rows, [99, 97, 76, 81, 78, 78], 22, (0,))
    lines(582, [
        "상한을 99백분위수로 내리면 가산액은 9.74에서 35.31로 늘고 손해분리안의 검증 편차도 커졌다.",
        "결합안은 허용오차를 넓힐수록 집단 경험의 가중치가 커졌다. 세 설정 모두 손해분리안보다 개발 편차가 컸다.",
    ], 9.45, 15.5)
    takeaway(625, "완전신뢰도에 필요한 노출량이 큰 이유", [
        "제한손해 평균 m은 141.77이다. 정규근사에서 허용오차를 ±10%, 신뢰수준을 95%로 설정했다.",
        "공통 과정분산 v는 계약별 잔차²를 노출량으로 나눠 합산한 뒤 잔차 자유도로 나눠 구했다.",
        "완전신뢰도 노출량 F = v × [1.96 ÷ (0.1 × m)]²로 약 261,904 계약-년이다. Z = min(1, √(집단 노출량 ÷ F)).",
        "30일 미만 계약은 노출량의 1.76%였으나 분산 계산에서 잔차² ÷ 노출량 합계의 65.22%를 차지했다.",
        "단기 계약의 손해가 추정 분산을 키워 자기 집단에 주는 가중치를 낮추는 방향으로 작용했다.",
    ])
    end("자료  계약 단위 쌍체 부트스트랩 및 요율안별 검증 기록   [3, 4]   ·   신뢰도 기준은 정규근사에 따른 가정")


def closing():
    start(10, "연구용 요율표의 채택 근거와 적용 범위", [
        "개발 검증 결과에 따라 99.9백분위수 손해분리안을 채택했다. 이 요율표는 관측 자료에서 계약-년당",
        "기대 손해액을 추정한다. 실제 판매 보험료를 정하려면 사업비, 위험부담과 이익 등도 별도로 산정해야 한다.",
    ])
    heading(173, "분석 결과가 의사결정에 미친 영향")
    for i, (label, a, b) in enumerate([
        ("채택", "손해분리안은 상수 모형보다 고정 평가 편차가 17.11% 낮았다. 초과손해까지 비용에",
         "포함하면서 연령과 할인·할증에 따른 순보험료 산출 과정을 설명할 수 있다."),
        ("비교 기준", "GLM은 빈도와 심도의 기여를 구분할 수 있고 고정 평가의 평균 절대 오차가 가장 작았다.",
         "원시 경험요율은 고정 평가 편차가 가장 낮았다. 두 방법 모두 후속 비교의 기준으로 남겼다."),
        ("채택 보류", "신뢰도 결합안은 요율을 안정시켰지만 희소 집단의 검증 편차를 키웠다. 같은 할인·할증",
         "구간의 다른 연령집단이 유사한 위험을 가진다는 가정부터 다시 점검할 필요가 있다."),
    ]):
        y = 201 + 52 * i
        text(LEFT, y, label, 10.25, "KB", TEAL)
        lines(y, [a, b], 9.85, 15.5, x=LEFT + 73, width=WIDTH - 73)
        line(LEFT, y + 32, RIGHT, y + 32)
    heading(373, "결론을 적용할 때 고려할 세 가지 한계")
    lines(398, [
        "표본 범위    단일 보험사의 과거 자료다. GLM 평가에 이미 사용한 표본이라 같은 포트폴리오의 방법 간",
        "비교에 적합하다. 다른 시기와 보험사에서도 성능이 유지되는지는 독립된 자료로 확인해야 한다.",
    ], 9.85, 15.5)
    lines(440, [
        "측정 시점    할인·할증 지수를 언제 산정했는지 확인하기 어렵다. 계약·사고 날짜와 손해진전 이력도",
        "부족해 계약 체결 시점의 변수 가용성이나 최종 지급손해액을 검증하기 어렵다.",
    ], 9.85, 15.5)
    lines(482, [
        "꼬리위험    평가 표본에서 상한을 넘은 청구가 6건이었다. 관측 O/E를 전체 요율에 일괄 적용하면",
        "이 표본의 대형손해에 지나치게 맞출 위험이 있다. 여러 연도의 자료로 초과손해 수준을 재평가해야 한다.",
    ], 9.85, 15.5)
    heading(545, "재현과 검산")
    lines(569, [
        "Python 3.11에서 원본 파일과 계약·청구 연결, 5겹 분할, 모형 계수와 예측, 손해액 분해를 검산했다.",
        "로컬 실행 파일은 02_actuarial_modeling/run_project2.ps1이다. 자동 검사 6개를 통과했다.",
        "프로젝트 책임자가 연구 방향과 방법을 승인했고 Codex가 구현, 실행, 검산과 보고서 작성을 지원했다.",
    ], 9.55, 15.5)
    heading(644, "자료와 참고문헌", "제목을 누르면 원문으로 이동")
    sources = [
        ("CASdatasets 1.2-0. French Motor Third-Part Liability datasets, freMTPL2freq & freMTPL2sev.",
         "https://dutangc.github.io/CASdatasets/reference/freMTPL.html"),
        ("Ohlsson & Johansson (2010). Non-Life Insurance Pricing with Generalized Linear Models. Springer.",
         "https://doi.org/10.1007/978-3-642-10791-7"),
        ("Werner & Modlin (2016). Basic Ratemaking, 5th ed. Casualty Actuarial Society, Ch. 6 & 12.",
         "https://www.casact.org/sites/default/files/2021-03/5_Werner_Modlin.pdf"),
        ("Actuarial Standards Board. ASOP No. 25, Credibility Procedures, sections 3.3 & 3.5.",
         "https://www.actuarialstandardsboard.org/asops/credibility-procedures/"),
    ]
    for i, (label, link) in enumerate(sources, 1):
        y = 648 + i * 24
        text(LEFT, y, f"[{i}]", 9.4, "AB", TEAL)
        text(LEFT + 23, y, label, 9.25, "AR", DARK)
        pdf.linkURL(link, (LEFT + 21, H - y - 3, RIGHT, H - y + 10), relative=0, thickness=0)
    end("PROJECT 02     /     Automobile Insurance Pricing     ·     freMTPL2")


def render():
    global pdf
    check_edition()
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    for alias, name in [("KR", "NotoSansKR-Regular"), ("KB", "NotoSansKR-Bold"),
                        ("AR", "arial"), ("AB", "arialbd")]:
        pdfmetrics.registerFont(TTFont(alias, str(fonts / f"{name}.ttf")))
    PDF.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH", str(int(Path(__file__).stat().st_mtime)))
    pdf = Canvas(str(PDF), pagesize=A4, pageCompression=1, invariant=1, lang="ko-KR")
    pdf.setTitle("자동차보험 순보험료 산출과 대형손해 위험 | Project 2")
    pdf.setSubject("프랑스 자동차보험 자료를 활용한 빈도·심도 GLM 및 계리 요율 비교")
    pdf.setAuthor("Project 2 | Actuarial Pricing")
    pdf.setCreator("Project 2 / render_report.py")
    for page in [cover, study_design, baseline_page, methods_page, rating_grid, model_comparison,
                 large_losses, credibility, sensitivity, closing]:
        page()
    pdf.save()
    print(f"Created {len(BOOK)} pages: {PDF.name}")


if __name__ == "__main__":
    render()

