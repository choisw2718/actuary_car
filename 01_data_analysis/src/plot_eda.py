"""Render the first EDA figure from the saved driver-age estimates."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "data/processed/.matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from analyze_eda import SUMMARY_PATH


FIGURE_PATH = SUMMARY_PATH.parents[1] / "figures" / "driver_age_eda.png"


def main():
    summary = pd.read_csv(SUMMARY_PATH)
    portfolio = summary.loc[summary["factor"] == "portfolio"].iloc[0]
    driver_age = summary.loc[summary["factor"] == "driver_age"].reset_index(drop=True)
    metrics = [
        ("frequency_per_100_policy_years", "Claim frequency", "Claims per 100 policy-years"),
        ("severity_per_claim", "Claim severity", "Observed loss per claim"),
        ("observed_pure_premium_per_policy_year", "Observed pure premium", "Observed loss per policy-year"),
    ]

    ink, muted, teal, grid_color = "#192d3c", "#435a69", "#08766e", "#e0e8ea"
    baseline_color = "#855025"
    figure, axes = plt.subplots(1, 3, figsize=(12.4, 5.0), sharey=True, facecolor="white")
    figure.subplots_adjust(left=0.145, right=0.965, bottom=0.22, top=0.75, wspace=0.26)
    positions = np.arange(len(driver_age))
    for axis, (metric, title, unit) in zip(axes, metrics, strict=True):
        lower = driver_age[f"{metric}_lower_95pct"]
        upper = driver_age[f"{metric}_upper_95pct"]
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=grid_color, linewidth=0.75)
        axis.axvline(portfolio[metric], color=baseline_color, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        axis.hlines(positions, lower, upper, color=teal, linewidth=1.6, zorder=2)
        axis.vlines(lower, positions - 0.06, positions + 0.06, color=teal, linewidth=1, zorder=2)
        axis.vlines(upper, positions - 0.06, positions + 0.06, color=teal, linewidth=1, zorder=2)
        axis.scatter(driver_age[metric], positions, color=teal, edgecolor="white", linewidth=0.5, s=34, zorder=3)
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=ink, pad=11)
        axis.set_xlabel(unit, fontsize=9.5, color=muted, labelpad=8)
        axis.set_xlim(0, max(upper.max(), driver_age[metric].max(), float(portfolio[metric])) * 1.09)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.tick_params(axis="both", length=0, colors=muted, labelsize=9)
        axis.spines[["left", "right", "top", "bottom"]].set_visible(False)

    axes[0].set_yticks(positions, [label.replace("-", "–") for label in driver_age["group"]])
    axes[0].set_ylim(len(positions) - 0.55, -0.45)
    axes[0].set_ylabel("Driver age (years)", fontsize=10, color=ink, labelpad=12)
    figure.text(0.055, 0.915, "Claim experience by driver age", color=ink, fontsize=23, fontweight="bold")
    figure.text(
        0.055, 0.851,
        f"French motor liability insurance  ·  EDA sample: {int(portfolio['policy_count']):,} contracts "
        f"and {int(portfolio['claim_count']):,} claims",
        color=muted, fontsize=10.5,
    )
    handles = [
        Line2D([0], [0], color=teal, marker="o", markersize=5, label="Estimate and 95% contract bootstrap interval"),
        Line2D([0], [0], color=baseline_color, linestyle=(0, (4, 3)), label="Overall EDA estimate"),
    ]
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.048, 0.075), frameon=False, ncol=2, fontsize=9)
    figure.text(0.055, 0.05, "Source: CASdatasets 1.2-0 (freMTPL2). Amounts are in source units.", color=muted, fontsize=8.5)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=180, facecolor="white")
    plt.close(figure)
    print(FIGURE_PATH.name)


if __name__ == "__main__":
    main()
