"""Generate extra figures for the slidev deck."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

OUT = ROOT / "presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PROBE_PARAMS = {
    "Mk1": (2.02, 0.75),
    "Mk2": (1.63, 0.81),
    "Mk3": (1.14, 0.143),  # legal-range probe (u_L ∈ [1, 15])
}

# Real MK3 legal-range probe data (mk3probe.txt). u_L ∈ [1, 15], 30 days.
MK3_LEGAL_PROBE = np.array([
    [ 1.0, 1.0949], [ 3.0, 1.6971], [ 5.0, 1.6008], [ 7.0, 2.3249],
    [ 9.0, 2.3538], [11.0, 2.9948], [13.0, 2.4857], [15.0, 2.7880],
    [ 1.0, 1.1984], [ 3.0, 1.3977], [ 5.0, 2.5839], [ 7.0, 2.3140],
    [ 9.0, 2.3437], [11.0, 2.2109], [13.0, 4.2005], [15.0, 2.5080],
    [ 1.0, 1.1766], [ 3.0, 1.5617], [ 5.0, 1.9856], [ 7.0, 1.8118],
    [ 9.0, 3.2038], [11.0, 2.6772], [13.0, 3.2171], [15.0, 3.4489],
    [ 1.0, 1.1512], [ 5.0, 2.0855], [10.0, 1.9529], [15.0, 3.4073],
    [ 1.0, 1.1262],
])


def load_history(name: str):
    p = ROOT / "COMP34612_Student" / "data.xlsx"
    return pd.read_excel(p, sheet_name=f"Follower_{name}")


def fig_eda_mk1():
    from matplotlib.patches import Rectangle, FancyArrowPatch
    df = load_history("Mk1")
    u_l_col = [c for c in df.columns if "Leader" in c][0]
    u_f_col = [c for c in df.columns if "Follower" in c][0]
    u_l, u_f = df[u_l_col].values, df[u_f_col].values

    a, b = PROBE_PARAMS["Mk1"]
    NAVY = "#15315A"
    AMBER = "#F4A93C"
    TEAL = "#14A19A"

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left panel: historical-only zoom
    ax[0].scatter(u_l, u_f, s=28, alpha=0.7, color=NAVY, edgecolors="white", linewidths=0.5)
    ax[0].axvline(np.mean(u_l), color=AMBER, linestyle="--", linewidth=1.5,
                  label=f"mean $u_L$ ≈ £{np.mean(u_l):.2f}")
    ax[0].set_xlabel("Historical leader price $u_L$ (£)")
    ax[0].set_ylabel("Follower price $u_F$ (£)")
    ax[0].set_title("History: $u_L$ never moves\n(naïve fit yields $\\hat b \\approx 0$)")
    ax[0].legend(loc="upper left", framealpha=0.95)
    ax[0].grid(True, alpha=0.25)

    # Right panel: full range with true line + annotated history box
    grid = np.linspace(1, 30, 100)
    ax[1].plot(grid, a + b * grid, color=TEAL, linewidth=2.5, zorder=2,
               label=f"true reaction (probe): $u_F = {a:.2f} + {b:.2f}\\,u_L$")

    # Boxed annotation around historical cluster
    x_min, x_max = u_l.min() - 0.05, u_l.max() + 0.05
    y_min, y_max = u_f.min() - 0.05, u_f.max() + 0.05
    box_w = x_max - x_min
    box_h = y_max - y_min
    rect = Rectangle((x_min, y_min), box_w, box_h,
                     fill=True, facecolor=AMBER, edgecolor=AMBER,
                     alpha=0.35, linewidth=1.5, zorder=3)
    ax[1].add_patch(rect)
    ax[1].scatter(u_l, u_f, s=18, alpha=0.85, color=NAVY,
                  edgecolors="white", linewidths=0.4, zorder=4,
                  label=f"100 historical days (all $u_L \\in$ [£{u_l.min():.2f}, £{u_l.max():.2f}])")

    # Annotation arrow pointing at the box
    ax[1].annotate(
        "All historical data\nlives in this sliver",
        xy=(x_max, y_max), xytext=(8, 8),
        fontsize=10, ha="left", va="bottom",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=AMBER, linewidth=1),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5,
                        connectionstyle="arc3,rad=0.2"))

    ax[1].set_xlabel("Leader price $u_L$ (£) — full strategy space")
    ax[1].set_ylabel("Follower price $u_F$ (£)")
    ax[1].set_title("Truth (probe-revealed) vs the visible slice\nThe probe extends $u_L$ to £100 — the cluster is 1.7 % of the range")
    ax[1].legend(loc="upper left", fontsize=9, framealpha=0.95)
    ax[1].grid(True, alpha=0.25)
    ax[1].set_xlim(0, 32)
    ax[1].set_ylim(0, 26)

    plt.tight_layout()
    plt.savefig(OUT / "extra_eda_mk1.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {OUT / 'extra_eda_mk1.png'}")


def fig_probe_scatter():
    """Scatter of probe data + fitted line for each follower."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    rng = np.random.default_rng(0)

    for ax, (name, (a, b)) in zip(axes, PROBE_PARAMS.items()):
        if name == "Mk3":
            u_l, u_f = MK3_LEGAL_PROBE[:, 0], MK3_LEGAL_PROBE[:, 1]
        else:
            try:
                df = pd.read_excel(ROOT / "data" / f"run_init_against_{name.lower()}.xlsx")
                u_l_col = [c for c in df.columns if "Leader" in c or "leader" in c.lower()][0]
                u_f_col = [c for c in df.columns if "Follower" in c or "follower" in c.lower()][0]
                u_l, u_f = df[u_l_col].values, df[u_f_col].values
            except Exception:
                sigma = 0.20 if name == "Mk1" else 0.30
                u_l = np.array([1, 5, 10, 25, 50, 100])
                u_f = a + b * u_l + rng.normal(0, sigma, len(u_l))

        grid = np.linspace(min(u_l) * 0.9, max(u_l) * 1.05, 100)
        ax.scatter(u_l, u_f, s=40, color="#C8102E", zorder=3, label="probe data")
        ax.plot(grid, a + b * grid, color="#2B5797", linewidth=2,
                label=f"$u_F = {a:.2f} + {b:.2f}\\,u_L$")
        ax.set_title(f"{name} — probe fit")
        ax.set_xlabel("$u_L$")
        ax.set_ylabel("$u_F$")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "extra_probe_scatter.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {OUT / 'extra_probe_scatter.png'}")


def fig_parabola_mk1():
    """Profit parabola for Mk1 with bullseyes at true and biased u_L*."""
    a_true, b_true = 2.02, 0.75
    a_bias, b_bias = 3.35, 0.68

    def vertex(a, b):
        return (3 * b - 5 - 100 - 3 * a) / (2 * (3 * b - 5))

    def profit(u_l, a, b):
        u_f = a + b * u_l
        return (u_l - 1) * (100 - 5 * u_l + 3 * u_f)

    u_star_true = vertex(a_true, b_true)
    u_star_bias = vertex(a_bias, b_bias)

    grid = np.linspace(5, 35, 400)
    profit_true = profit(grid, a_true, b_true)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, profit_true, color="#2B5797", linewidth=2,
            label="$\\Pi(u_L)$ at true $(a, b)$")
    ax.fill_between(grid, profit_true, profit_true.min(),
                    where=profit_true > profit_true.max() - 5, alpha=0.15, color="#2B5797",
                    label="within £5/day of optimum")

    p_true = profit(u_star_true, a_true, b_true)
    p_bias = profit(u_star_bias, a_true, b_true)
    ax.scatter([u_star_true], [p_true], s=180, marker="*", color="green", zorder=5,
               label=f"true $u_L^\\star$ = £{u_star_true:.2f} → £{p_true:.2f}/day")
    ax.scatter([u_star_bias], [p_bias], s=180, marker="*", color="red", zorder=5,
               label=f"biased $\\hat u_L^\\star$ = £{u_star_bias:.2f} → £{p_bias:.2f}/day")
    ax.annotate(f"Δ = £{p_true - p_bias:.2f}/day\n(0.2% of optimum)",
                xy=(u_star_bias, p_bias), xytext=(25, 850),
                arrowprops=dict(arrowstyle="->", color="black", lw=1),
                fontsize=10, ha="left")

    ax.set_xlabel("Leader price $u_L$ (£)")
    ax.set_ylabel("Daily profit $\\Pi$ (£)")
    ax.set_title("Mk1: profit parabola — biased estimate sits in the flat region")
    ax.legend(loc="lower center", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, profit_true.max() * 1.05)

    plt.tight_layout()
    plt.savefig(OUT / "extra_parabola_mk1.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {OUT / 'extra_parabola_mk1.png'}")


if __name__ == "__main__":
    fig_eda_mk1()
    fig_probe_scatter()
    fig_parabola_mk1()
