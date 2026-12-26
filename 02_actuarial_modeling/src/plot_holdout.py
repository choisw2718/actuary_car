"""Plot observed and predicted claim frequency and pure premium by driver age."""

import os

from baseline_model import PROJECT_DIR

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".venv" / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd


def main():
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    output = PROJECT_DIR / "outputs"
    calibration = pd.read_csv(output / "holdout_calibration.csv")
    glm = calibration.loc[calibration["model"].eq("poisson_gamma_glm")]
    portfolio = glm.loc[glm["factor"].eq("portfolio")].iloc[0]
    age = glm.loc[glm["factor"].eq("driver_age")]
    positions = np.arange(len(age))
    panels = [
        (100 * age["actual_claims"] / age["exposure_years"], 100 * age["expected_claims"] / age["exposure_years"],
         "청구 빈도", "100 계약-년당 청구 수"),
        (age["actual_pure_premium"], age["expected_pure_premium"], "순보험료", "계약-년당 손해액  ·  로그 눈금"),
    ]

    ink, muted, observed, predicted = "#192d3c", "#435a69", "#08766e", "#a35324"
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.75), sharey=True, facecolor="white")
    figure.subplots_adjust(left=0.14, right=0.96, bottom=0.265, top=0.76, wspace=0.23)
    for axis, (actual, expected, title, units) in zip(axes, panels, strict=True):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e8ea", linewidth=0.75)
        axis.hlines(positions, np.minimum(actual, expected), np.maximum(actual, expected), color="#abb9bf", linewidth=1.2)
        axis.scatter(actual, positions, color=observed, label="관측", s=36, zorder=3)
        axis.scatter(expected, positions, color=predicted, marker="D", label="Poisson–Gamma GLM", s=34, zorder=3)
        axis.set_title(title, loc="left", color=ink, fontsize=13, fontweight="bold", pad=10)
        axis.set_xlabel(units, color=muted, fontsize=9.5, labelpad=9)
        axis.set_xlim(0, 1.11 * max(actual.max(), expected.max()))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.tick_params(axis="both", length=0, colors=muted, labelsize=9.5)
        axis.spines[["left", "right", "top", "bottom"]].set_visible(False)
    axes[1].set_xscale("log")
    axes[1].set_xlim(82, 3500)
    axes[1].set_xticks([100, 200, 500, 1000, 2500], ["100", "200", "500", "1,000", "2,500"])
    axes[1].minorticks_off()
    for field, color in (("actual_pure_premium", observed), ("expected_pure_premium", predicted)):
        value = age.iloc[0][field]
        axes[1].annotate(f"{value:,.2f}", (value, 0), xytext=(0, -9), textcoords="offset points",
                         ha="center", va="top", color=color, fontsize=9, weight="bold")
    axes[0].set_yticks(positions, [label.replace("-", "–") for label in age["group"]])
    axes[0].set_ylim(len(age) - 0.55, -0.45)
    axes[0].set_ylabel("운전자 연령 (세)", color=ink, fontsize=9.5, labelpad=10)
    figure.text(0.05, 0.905, "18–24세의 청구 빈도는 높게, 순보험료는 낮게 예측했다", color=ink, fontsize=18, fontweight="bold")
    figure.text(0.05, 0.838, f"운전자 연령별 관측값과 GLM 예측값   |   고정 평가 {int(portfolio['contracts']):,}계약",
                color=muted, fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.045, 0.075), ncol=2, frameon=False, fontsize=9)
    figure.text(0.05, 0.05, "CASdatasets 1.2-0 · freMTPL2   |   오른쪽 그래프에서 같은 간격은 같은 배율을 나타낸다.",
                color=muted, fontsize=8.5)
    figure.savefig(output / "holdout_driver_age_calibration.png", dpi=180, facecolor="white")
    plt.close(figure)
    print("holdout_driver_age_calibration.png")


if __name__ == "__main__":
    main()
