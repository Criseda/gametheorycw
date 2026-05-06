"""
Generate presentation figures for the COMP34612 pricing-game project.

Run from repository root:
    uv run python visuals/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


OUT_DIR = Path(__file__).resolve().parent / "generated"

COLORS = {
    "bayesian": "#2F6B4F",
    "profit": "#2D6CDF",
    "thompson": "#7A3E9D",
    "adaptive": "#3A8EBA",
    "rolling": "#D9822B",
    "rls": "#626E7B",
    "accent": "#C23B22",
    "mk1": "#2D6CDF",
    "mk2": "#2F6B4F",
    "mk3": "#D9822B",
}


PUBLIC_RESULTS = {
    "Bayesian": {
        "MK1": 28741.610793,
        "MK2": 31531.078030,
        "MK3": 15947.892884,
    },
    "Robust Profit Bayesian": {
        "MK1": 28845.453687,
        "MK2": 31601.666129,
        "MK3": 16031.734943,
    },
    "Rolling CV OLS": {
        "MK1": 28935.517912,
        "MK2": 31244.697342,
        "MK3": 16027.635588,
    },
    "Thompson Bayesian": {
        "MK1": 28550.378993,
        "MK2": 31587.675645,
        "MK3": 16017.891064,
    },
    "Adaptive Probe": {
        "MK1": 28580.951903,
        "MK2": 31590.219681,
        "MK3": 15978.501016,
    },
    "RLS": {
        "MK1": 28563.776457,
        "MK2": 31425.743139,
        "MK3": 15934.411493,
    },
}

ITERATION_TOTALS = {
    "Original\nBayesian": 76220.581707,
    "Profit\nBayesian": 76362.861080,
    "Experiment\nRound 1": 76471.453827,
    "Experiment\nRound 2": 76478.854759,
    "Final Robust\nBayesian": 76478.854759,
}

ROBUSTNESS_P10 = {
    "MK1-like": {
        "Best robust Bayesian": 15642.2,
        "Baseline profit Bayesian": 15627.2,
    },
    "MK2-like": {
        "Best robust Bayesian": 16021.3,
        "Baseline profit Bayesian": 16011.8,
    },
    "MK3-like": {
        "Best robust Bayesian": 14399.7,
        "Baseline profit Bayesian": 14389.9,
    },
}


def approach_total(name: str) -> float:
    return sum(PUBLIC_RESULTS[name][follower] for follower in ("MK1", "MK2", "MK3"))


def configure_style():
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.8,
        }
    )


def save(fig: plt.Figure, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    svg = OUT_DIR / f"{stem}.svg"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {png.relative_to(Path.cwd())}")
    print(f"wrote {svg.relative_to(Path.cwd())}")


def fmt_k(value: float) -> str:
    return f"{value / 1000:.2f}k"


def figure_total_profit_ranking():
    names = [
        "RLS",
        "Adaptive Probe",
        "Thompson Bayesian",
        "Bayesian",
        "Rolling CV OLS",
        "Robust Profit Bayesian",
    ]
    totals = [approach_total(name) for name in names]
    colors = [
        COLORS["rls"],
        COLORS["adaptive"],
        COLORS["thompson"],
        COLORS["bayesian"],
        COLORS["rolling"],
        COLORS["profit"],
    ]

    fig, ax = plt.subplots(figsize=(11.5, 6.3))
    y = np.arange(len(names))
    bars = ax.barh(y, totals, color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("30-day total profit across MK1, MK2, MK3")
    ax.set_title("Our Method Comparison: Total Profit")
    ax.set_xlim(75800, 76580)

    for bar, value in zip(bars, totals):
        ax.text(
            value + 12,
            bar.get_y() + bar.get_height() / 2,
            fmt_k(value),
            va="center",
            fontweight="bold",
        )

    baseline = approach_total("Bayesian")
    ax.axvline(baseline, color="#333333", linestyle="--", linewidth=1.2)
    ax.text(baseline + 8, len(names) - 0.15, "Original Bayesian", rotation=90, va="top")
    save(fig, "01_total_profit_ranking")


def figure_per_follower_profit():
    approaches = [
        "RLS",
        "Bayesian",
        "Rolling CV OLS",
        "Robust Profit Bayesian",
    ]
    followers = ["MK1", "MK2", "MK3"]
    colors = [COLORS["rls"], COLORS["bayesian"], COLORS["rolling"], COLORS["profit"]]

    x = np.arange(len(followers))
    width = 0.18
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for idx, approach in enumerate(approaches):
        values = [PUBLIC_RESULTS[approach][f] for f in followers]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=approach, color=colors[idx])
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 450,
                fmt_k(value),
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(followers)
    ax.set_ylabel("30-day profit")
    ax.set_title("Per-Follower Profit: Our Main Methods")
    ax.legend(ncol=2, frameon=False, loc="upper left")
    ax.set_ylim(0, 35000)
    save(fig, "02_per_follower_profit")


def figure_bayesian_improvement_waterfall():
    followers = ["MK1", "MK2", "MK3"]
    baseline = PUBLIC_RESULTS["Bayesian"]
    robust = PUBLIC_RESULTS["Robust Profit Bayesian"]
    deltas = [robust[f] - baseline[f] for f in followers]
    total_delta = sum(deltas)

    labels = ["Original\nBayesian"] + [f"{f}\nchange" for f in followers] + ["Robust Profit\nBayesian"]
    starts = [approach_total("Bayesian")]
    for delta in deltas[:-1]:
        starts.append(starts[-1] + delta)
    final_total = approach_total("Robust Profit Bayesian")

    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.bar(0, starts[0], color=COLORS["bayesian"], width=0.58)
    cumulative = starts[0]
    for idx, delta in enumerate(deltas, start=1):
        color = [COLORS["mk1"], COLORS["mk2"], COLORS["mk3"]][idx - 1]
        ax.bar(idx, delta, bottom=cumulative, color=color, width=0.58)
        ax.text(idx, cumulative + delta + 9, f"+{delta:.1f}", ha="center", fontweight="bold")
        cumulative += delta
    ax.bar(4, final_total, color=COLORS["profit"], width=0.58)

    ax.text(0, starts[0] + 12, fmt_k(starts[0]), ha="center", fontweight="bold")
    ax.text(4, final_total + 12, fmt_k(final_total), ha="center", fontweight="bold")
    ax.text(
        2,
        final_total + 55,
        f"Total gain: +{total_delta:.1f}",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("30-day total profit")
    ax.set_title(
        "Robust Profit Bayesian Improvement Over Original Bayesian",
        pad=24,
    )
    ax.set_ylim(76000, 76550)
    save(fig, "03_bayesian_improvement_waterfall")


def figure_iteration_progress():
    names = list(ITERATION_TOTALS.keys())
    values = list(ITERATION_TOTALS.values())
    colors = [
        COLORS["bayesian"],
        COLORS["profit"],
        "#3A8EBA",
        "#5B5FC7",
        COLORS["profit"],
    ]

    fig, ax = plt.subplots(figsize=(11.4, 6.1))
    bars = ax.bar(names, values, color=colors, width=0.62)
    ax.set_ylabel("30-day total profit")
    ax.set_title("Robust Bayesian Development Progress")
    ax.set_ylim(76150, 76650)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 10,
            fmt_k(value),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    baseline = approach_total("Bayesian")
    ax.axhline(baseline, color="#333333", linestyle="--", linewidth=1.2)
    # Place label below the dashed line so it doesn't overlap the bar above.
    ax.text(
        0.05,
        baseline - 8,
        "Original Bayesian baseline",
        ha="left",
        va="top",
        fontsize=10,
        color="#333333",
    )
    save(fig, "04_iteration_progress")


def figure_robustness_p10():
    families = list(ROBUSTNESS_P10.keys())
    best = [ROBUSTNESS_P10[f]["Best robust Bayesian"] for f in families]
    baseline = [ROBUSTNESS_P10[f]["Baseline profit Bayesian"] for f in families]

    x = np.arange(len(families))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    bars1 = ax.bar(x - width / 2, baseline, width, label="Baseline profit Bayesian", color="#8A94A6")
    bars2 = ax.bar(x + width / 2, best, width, label="Selected robust variant", color=COLORS["profit"])

    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 18,
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_ylabel("10th percentile profit in perturbation stress test")
    ax.set_title("Robustness Stress Test: Lower-Tail Performance")
    ax.legend(frameon=False)
    ax.set_ylim(14000, 16250)
    save(fig, "05_robustness_p10")


def figure_algorithm_flow():
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    boxes = [
        ("Historical data\nMK-specific", 0.05, 0.61, 0.15, 0.13, COLORS["bayesian"]),
        ("Robust prior\nMAD outlier filter", 0.27, 0.61, 0.15, 0.13, COLORS["profit"]),
        ("Live update\nfrom yesterday", 0.49, 0.61, 0.15, 0.13, COLORS["mk2"]),
        ("Bayesian refit\nshrinkage + slope clip", 0.71, 0.61, 0.19, 0.13, COLORS["thompson"]),
        ("Candidate prices\nlocal grid", 0.20, 0.30, 0.17, 0.13, COLORS["mk1"]),
        ("Risk-adjusted\nprofit scoring", 0.43, 0.30, 0.17, 0.13, COLORS["mk3"]),
        ("Next leader price\nu_L(t)", 0.66, 0.30, 0.17, 0.13, COLORS["accent"]),
    ]

    def center(box):
        _, x, y, w, h, _ = box
        return x + w / 2, y + h / 2

    def draw_box(text, x, y, w, h, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.018,rounding_size=0.018",
            linewidth=0,
            facecolor=color,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="white",
            fontsize=10.5,
            fontweight="bold",
        )

    for text, x, y, w, h, color in boxes:
        draw_box(text, x, y, w, h, color)

    def straight_arrow(start, end, shrink=0.0):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=dict(
                arrowstyle="->",
                color="#333333",
                linewidth=1.8,
                shrinkA=shrink,
                shrinkB=shrink,
            ),
        )

    def elbow_arrow(points):
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                transform=ax.transAxes,
                color="#333333",
                linewidth=1.8,
                solid_capstyle="projecting",
                solid_joinstyle="miter",
            )
        straight_arrow(points[-2], points[-1], shrink=0.0)

    # Top row: data and model update.
    for left, right in [(boxes[0], boxes[1]), (boxes[1], boxes[2]), (boxes[2], boxes[3])]:
        straight_arrow((left[1] + left[3], center(left)[1]), (right[1], center(right)[1]), shrink=0.0)

    # Right-angle handoff from model refit to decision grid.
    elbow_arrow(
        [
            (boxes[3][1] + boxes[3][3] / 2, boxes[3][2]),
            (boxes[3][1] + boxes[3][3] / 2, 0.49),
            (boxes[4][1] + boxes[4][3] / 2, 0.49),
            (boxes[4][1] + boxes[4][3] / 2, boxes[4][2] + boxes[4][4]),
        ]
    )

    # Bottom row: action selection.
    for left, right in [(boxes[4], boxes[5]), (boxes[5], boxes[6])]:
        straight_arrow((left[1] + left[3], center(left)[1]), (right[1], center(right)[1]), shrink=0.0)

    # Feedback loop routed below the boxes with right-angle segments.
    elbow_arrow(
        [
            (boxes[6][1] + boxes[6][3] / 2, boxes[6][2]),
            (boxes[6][1] + boxes[6][3] / 2, 0.18),
            (boxes[2][1] + boxes[2][3] / 2, 0.18),
            (boxes[2][1] + boxes[2][3] / 2, boxes[2][2]),
        ]
    )

    ax.text(
        0.5,
        0.88,
        "Robust Profit Bayesian Pipeline",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.09,
        "The bottom feedback path means each realised follower response is used in the next day's live update.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        color="#333333",
    )
    ax.text(
        0.5,
        0.045,
        "Key design: exploit the known demand model while regularising follower-response learning for hidden MK4/MK5/MK6-style perturbations.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
    )
    save(fig, "06_algorithm_flow")


def main():
    configure_style()
    figure_total_profit_ranking()
    figure_per_follower_profit()
    figure_bayesian_improvement_waterfall()
    figure_iteration_progress()
    figure_robustness_p10()
    figure_algorithm_flow()


if __name__ == "__main__":
    main()
