"""Render within-band age comparisons and large-loss sensitivity from saved tables."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "data/processed/.matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from analyze_age_strata import SENSITIVITY_PATH, STRATA_PATH


FIGURE_DIR = STRATA_PATH.parents[1] / "figures"
INK = "#192d3c"
MUTED = "#435a69"
TEAL = "#08766e"
SOURCE = "Source: CASdatasets 1.2-0 (freMTPL2), frozen EDA sample."


def format_ratio_axis(axis, limits, candidates=(0.25, 0.5, 1, 2, 4, 8, 16)):
    low, high = limits
    ticks = [tick for tick in candidates if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e0e8ea", linewidth=0.75)
    axis.axvline(1, color="#855025", linestyle=(0, (4, 3)), linewidth=1.2)
    axis.tick_params(axis="both", length=0, colors=MUTED, labelsize=9.5)
    axis.spines[["left", "right", "top", "bottom"]].set_visible(False)


def plot_intervals(axis, table, metric, positions, color, marker="o"):
    lower = table[f"{metric}_lower_95pct"]
    upper = table[f"{metric}_upper_95pct"]
    axis.hlines(positions, lower, upper, color=color, linewidth=1.4, zorder=2)
    axis.vlines(lower, positions - 0.055, positions + 0.055, color=color, linewidth=1, zorder=2)
    axis.vlines(upper, positions - 0.055, positions + 0.055, color=color, linewidth=1, zorder=2)
    axis.scatter(table[metric], positions, color=color, marker=marker, edgecolor="white", linewidth=0.55, s=36, zorder=3)


def comparison_figure():
    table = pd.read_csv(STRATA_PATH)
    table = table.loc[table["scenario"].eq("observed")]
    bonus = table.loc[table["stratification"].eq("bonus_malus")]
    vehicle = table.loc[table["stratification"].eq("vehicle_age")]
    rows = pd.concat([bonus, vehicle], ignore_index=True)
    positions = np.r_[np.arange(len(bonus)), np.arange(len(vehicle)) + len(bonus) + 1]
    labels = [band.replace("<=", "≤").replace("-", "–") for band in bonus["bonus_malus"]]
    labels.extend(f"{band.replace('-', '–')} years" for band in vehicle["vehicle_age"])
    metrics = [("frequency_ratio", "Claim frequency ratio"), ("pure_premium_ratio", "Observed pure premium ratio")]
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 6.1), sharey=True, facecolor="white")
    figure.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.77, wspace=0.22)
    for axis, (metric, title) in zip(axes, metrics, strict=True):
        lower = min(0.78, rows[f"{metric}_lower_95pct"].min())
        upper = max(1.28, rows[f"{metric}_upper_95pct"].max())
        format_ratio_axis(axis, (lower * 0.88, upper * 1.12))
        plot_intervals(axis, rows, metric, positions, TEAL)
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=10)
        axis.axhline(4.95, color="#e0e8ea", linewidth=0.75, zorder=0)
    axes[0].set_yticks(positions, labels)
    axes[0].set_ylim(10.6, -0.85)
    for axis in axes:
        axis.set_xlabel("Age 18–24 / age 25+", color=MUTED, fontsize=9.5, labelpad=9)
    axis_positions = axes[0].get_yaxis_transform()
    axes[0].text(-0.075, -0.62, "Bonus–malus", transform=axis_positions, ha="right", va="center",
                 color=INK, fontweight="bold", fontsize=9.5)
    axes[0].text(-0.075, 5.37, "Vehicle age", transform=axis_positions, ha="right", va="center",
                 color=INK, fontweight="bold", fontsize=9.5)
    figure.text(0.05, 0.915, "Younger drivers within the same risk bands", fontsize=22, fontweight="bold", color=INK)
    figure.text(0.05, 0.858, "Ages 18–24 compared with ages 25+ using observed losses", fontsize=10.5, color=MUTED)
    figure.text(0.05, 0.082, "Bars show 95% contract bootstrap intervals. Log ratio axes. Dashed line marks parity.",
                fontsize=9, color=MUTED)
    figure.text(0.05, 0.047, SOURCE, fontsize=8.5, color=MUTED)
    figure.savefig(FIGURE_DIR / "age_stratified_comparison.png", dpi=180, facecolor="white")
    plt.close(figure)


def sensitivity_figure():
    table = pd.read_csv(SENSITIVITY_PATH)
    positions = np.arange(len(table["adjustment"].unique()))
    cases = [
        ("observed", "Observed losses", TEAL, "o", -0.21),
        ("cap_p99_9", "Claim cap at 99.9th percentile", "#a35324", "s", 0),
        ("cap_p99", "Claim cap at 99th percentile", "#5263a0", "D", 0.21),
    ]
    figure, axis = plt.subplots(figsize=(10.4, 4.9), facecolor="white")
    figure.subplots_adjust(left=0.23, right=0.96, bottom=0.24, top=0.78)
    low = min(0.82, table["pure_premium_ratio_lower_95pct"].min() * 0.91)
    high = table["pure_premium_ratio_upper_95pct"].max() * 1.1
    format_ratio_axis(axis, (low, high), candidates=(0.75, 1, 1.5, 2, 3, 4, 6, 8))
    handles = []
    for scenario, name, color, marker, offset in cases:
        rows = table.loc[table["scenario"].eq(scenario)]
        plot_intervals(axis, rows, "pure_premium_ratio", positions + offset, color, marker)
        handles.append(Line2D([0], [0], color=color, marker=marker, markersize=5, label=name))

    axis.set_yticks(positions, ["Unadjusted", "Same bonus–malus mix", "Same vehicle-age mix", "Both factors standardized"])
    axis.set_ylim(3.65, -0.65)
    axis.set_xlabel("Observed pure premium ratio, age 18–24 / age 25+", color=MUTED, fontsize=10, labelpad=9)
    figure.text(0.05, 0.915, "How large losses affect the age gap", color=INK, fontsize=22, fontweight="bold")
    figure.text(0.05, 0.855, "Common exposure weights use the risk mix of ages 18–24", color=MUTED, fontsize=10.5)
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.043, 0.078), frameon=False, ncol=3, fontsize=9)
    figure.text(0.05, 0.048, SOURCE + " Log ratio axis. Bars show 95% contract bootstrap intervals.",
                color=MUTED, fontsize=8.5)
    figure.savefig(FIGURE_DIR / "age_large_loss_sensitivity.png", dpi=180, facecolor="white")
    plt.close(figure)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    comparison_figure()
    sensitivity_figure()
    print("age_stratified_comparison.png and age_large_loss_sensitivity.png")


if __name__ == "__main__":
    main()
