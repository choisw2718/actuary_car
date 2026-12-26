"""Plot small-cell stability alongside frozen-holdout error."""

import os

from baseline_model import PROJECT_DIR
from credibility_rates import COMBINED_METHOD, OUTPUT_DIR, SPLIT_METHOD

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".venv" / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd


def stability_figure():
    comparison = pd.read_csv(OUTPUT_DIR / "segment_metrics.csv")
    stability = pd.read_csv(OUTPUT_DIR / "rate_stability.csv")
    small = stability.loc[stability["small_claim_group"]]
    holdout = comparison.query("sample == 'holdout' and segment == 'sparse'").set_index("method")
    names = ["raw_experience", "credibility_full_loss", SPLIT_METHOD, COMBINED_METHOD]
    labels = ["원시 경험요율", "신뢰도만 적용", "손해분리", "손해분리 + 신뢰도"]
    colors = ["#6c8291", "#916039", "#17647c", "#08766e"]
    cv = 100 * small.groupby("method")["fold_cv"].median().reindex(names).to_numpy()
    deviance = holdout.loc[names, "tweedie_p1_5_deviance_per_policy_year"].to_numpy()

    ink, muted = "#192d3c", "#435a69"
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.85), facecolor="white", sharey=True)
    figure.subplots_adjust(left=0.19, right=0.95, bottom=0.25, top=0.71, wspace=0.20)
    panels = [
        (cv, labels, colors, "개발 표본의 요율 변동", "5개 적합 요율의 변동계수 중앙값"),
        (deviance, labels, colors, "고정 평가 표본의 예측 오차", "계약-년당 Tweedie 편차"),
    ]
    for axis, (values, ticks, palette, title, unit) in zip(axes, panels, strict=True):
        positions = np.arange(len(ticks))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e8ea", linewidth=0.8)
        axis.scatter(values, positions, color=palette, s=55, zorder=3)
        axis.set_yticks(positions, ticks)
        axis.set_ylim(len(ticks) - 0.55, -0.55)
        axis.set_title(title, loc="left", color=ink, fontsize=13, fontweight="bold", pad=11)
        axis.set_xlabel(unit, color=muted, fontsize=9, labelpad=9)
        axis.tick_params(axis="both", length=0, colors=muted, labelsize=9.5)
        axis.spines[["left", "right", "top", "bottom"]].set_visible(False)

    axes[0].set_xlim(0, max(cv) * 1.30)
    axes[0].xaxis.set_major_locator(MultipleLocator(5))
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[1].set_xlim(min(deviance) - 1, max(deviance) + 2)
    for position, value in enumerate(cv):
        axes[0].annotate(f"{value:.2f}%", (value, position), xytext=(7, 0), textcoords="offset points", va="center", color=ink)
    for position, value in enumerate(deviance):
        axes[1].annotate(f"{value:.2f}", (value, position), xytext=(7, 0), textcoords="offset points", va="center", color=ink)

    small_cells = small[["driver_age", "bonus_malus"]].drop_duplicates().shape[0]
    info = holdout.loc[SPLIT_METHOD]
    figure.text(0.05, 0.905, "희소 집단에서 요율은 얼마나 안정적이고 예측은 얼마나 정확한가", color=ink,
                fontsize=18, fontweight="bold")
    figure.text(0.05, 0.84, f"개발 전체 청구 50건 미만인 {small_cells}개 집단   |   "
                f"고정 평가 {int(info.contracts):,}계약 · 청구 {int(info.claims):,}건   |   두 지표 모두 낮을수록 좋음",
                color=muted, fontsize=10)
    figure.text(0.05, 0.075, "적합 표본이 서로 겹치므로 왼쪽 지표는 요율의 변동을 기술하는 용도로만 사용했다.",
                color=muted, fontsize=9)
    figure.text(0.05, 0.035, "CASdatasets 1.2-0 · freMTPL2", color=muted, fontsize=8.5)
    figure.savefig(OUTPUT_DIR / "stability_and_error.png", dpi=180, facecolor="white")
    plt.close(figure)
    print("stability_and_error.png")


def loss_figure():
    data = pd.read_csv(OUTPUT_DIR / "holdout_loss_layers.csv").query("driver_age == 'all'").iloc[0]
    share = data.excess_gap / data.loss_gap
    ink, muted, blue, orange = "#192d3c", "#435a69", "#17647c", "#b35722"
    fig, ax = plt.subplots(figsize=(11.6, 4.35), facecolor="white")
    fig.subplots_adjust(left=0.13, right=0.95, bottom=0.24, top=0.68)
    fig.text(0.05, 0.89, f"총손해액 과소예측분의 {share:.2%}가 상한을 넘은 손해에서 발생했다",
             color=ink, fontsize=18, weight="bold")
    fig.text(0.05, 0.82, f"고정 평가 {int(data.contracts):,}계약   |   개발 청구액 99.9백분위수 기준   |   "
             f"평가 청구 {int(data.claims):,}건 중 {int(data.over_cap_claims)}건이 상한 초과",
             color=muted, fontsize=10)
    limited = np.array([data.actual_limited, data.expected_limited]) / data.exposure_years
    excess = np.array([data.actual_excess, data.expected_excess]) / data.exposure_years
    y = [1, 0]
    ax.barh(y, limited, height=0.52, color=blue, label="제한손해")
    ax.barh(y, excess, height=0.52, left=limited, color=orange, label="초과손해")
    for pos, a, b in zip(y, limited, excess, strict=True):
        ax.text(a / 2, pos, f"{a:.2f}", ha="center", va="center", color="white", weight="bold", fontsize=12)
        if b > 20:
            ax.text(a+b/2, pos, f"{b:.2f}", ha="center", va="center", color="white", weight="bold", fontsize=12)
        else:
            ax.annotate(f"{b:.2f}", (a+b/2, pos-0.26), xytext=(0, -8), textcoords="offset points",
                        va="top", ha="center", color=orange, weight="bold")
        ax.text(a+b+3, pos, f"{a+b:.2f}", va="center", color=ink, weight="bold", fontsize=12)
    ax.set_yticks(y, ["관측", "예측"], fontsize=11, color=ink)
    ax.set_xlim(0, 1.13 * max(limited + excess))
    ax.set_ylim(-0.65, 1.42)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=12)
    ax.spines[:].set_visible(False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, borderaxespad=0, labelcolor=muted)
    fig.text(0.05, 0.115, f"계약-년당 관측과 예측의 차이    제한손해  {data.limited_gap/data.exposure_years:+.2f}"
             f"      초과손해  {data.excess_gap/data.exposure_years:+.2f}      합계  {data.loss_gap/data.exposure_years:+.2f}",
             color=ink, fontsize=11, weight="bold")
    fig.text(0.05, 0.045, "CASdatasets 1.2-0 · freMTPL2   |   금액은 계약-년당 원자료 단위이며 반올림 전 값으로 합산했다.",
             color=muted, fontsize=9)
    fig.savefig(OUTPUT_DIR / "loss_layers.png", dpi=180, facecolor="white")
    plt.close(fig)
    print("loss_layers.png")


def main():
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    stability_figure()
    loss_figure()


if __name__ == "__main__":
    main()
