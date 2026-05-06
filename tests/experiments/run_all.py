"""
Master experiment runner — three experiments for the Week-11 presentation.

Usage:
    uv run python -m tests.experiments.run_all

Outputs (presentation/figures/):
    - data/exp1_ab.csv               Bayesian vs RLS vs FollowerSpecific A/B totals
    - data/exp2_lambda_sweep.csv     λ-sweep totals
    - data/exp3_perturbation.csv     Mk4/5/6 robustness totals
    - exp1_profit_bars.png           Bar chart per follower per leader
    - exp1_per_day_profit.png        Per-day profit traces
    - exp1_outlier_robustness.png    Mk2 with/without Day-115 spike
    - exp1_theta_convergence.png     a, b convergence per leader for Mk1
    - exp2_lambda_heatmap.png        Heatmap of profit vs λ per follower
    - exp3_perturbation_heatmap.png  Profit vs (a-shift, b-shift) per follower
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.leaders.rls import RLSLeaderUnbound, RLSLeaderBound  # noqa: E402
from src.leaders.bayesian import BayesianLeaderUnbound, BayesianLeaderBound  # noqa: E402
from src.leaders.follower_specific import FSLeaderMk1, FSLeaderMk2, FSLeaderMk3  # noqa: E402
from tests.experiments._harness import (  # noqa: E402
    DEFAULT_PARAMS, run_one_simulation, run_seeds,
)

FIG_DIR = ROOT / "presentation" / "figures"
DATA_DIR = FIG_DIR / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_SEEDS = 30

# Map follower → (RLS factory, Bayesian factory, Follower-Specific factory)
LEADER_FACTORIES = {
    "Mk1": (RLSLeaderUnbound, BayesianLeaderUnbound, FSLeaderMk1),
    "Mk2": (RLSLeaderUnbound, BayesianLeaderUnbound, FSLeaderMk2),
    "Mk3": (RLSLeaderBound,   BayesianLeaderBound,   FSLeaderMk3),
}
LEADER_NAMES = ("RLS", "Bayesian", "FollowerSpecific")
FOLLOWERS = ("Mk1", "Mk2", "Mk3")


# ─── Experiment 1: A/B comparison ──────────────────────────────────────────────

def experiment_1_ab():
    print("\n=== Experiment 1: A/B (RLS vs Bayesian vs Follower-Specific) ===")
    rows = []
    profit_matrices = {}  # (leader, follower) -> matrix
    theta_matrices = {}

    for follower in FOLLOWERS:
        for leader_name, factory in zip(LEADER_NAMES, LEADER_FACTORIES[follower]):
            agg = run_seeds(factory, follower, n_seeds=N_SEEDS,
                            inject_spike=True)
            rows.append({
                "leader": leader_name,
                "follower": follower,
                "mean_total": agg["mean_total"],
                "std_total": agg["std_total"],
            })
            profit_matrices[(leader_name, follower)] = agg["profit_matrix"]
            theta_matrices[(leader_name, follower)] = (
                agg["theta_a_matrix"], agg["theta_b_matrix"])
            print(f"  {leader_name:18s} vs {follower}: "
                  f"£{agg['mean_total']:>10,.2f} ± {agg['std_total']:>7,.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp1_ab.csv", index=False)
    print(f"  → wrote {DATA_DIR / 'exp1_ab.csv'}")

    _plot_ab_bars(df)
    _plot_ab_per_day(profit_matrices)
    _plot_outlier_robustness()
    _plot_theta_convergence(theta_matrices)
    return df


def _plot_ab_bars(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot = df.pivot(index="follower", columns="leader", values="mean_total")
    err = df.pivot(index="follower", columns="leader", values="std_total")
    pivot = pivot[list(LEADER_NAMES)]
    err = err[list(LEADER_NAMES)]

    x = np.arange(len(pivot.index))
    width = 0.26
    colors = {"RLS": "#264653", "Bayesian": "#2A9D8F", "FollowerSpecific": "#E76F51"}
    for i, leader in enumerate(LEADER_NAMES):
        ax.bar(x + (i - 1) * width, pivot[leader], width,
               yerr=err[leader], capsize=3,
               label=leader, color=colors[leader])
        for j, v in enumerate(pivot[leader]):
            ax.text(x[j] + (i - 1) * width, v + 200, f"£{v/1000:.1f}k",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("Mean 30-day profit (£)")
    ax.set_title(f"Total profit per leader per follower  (N={N_SEEDS} seeds, mean ± std)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_profit_bars.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp1_profit_bars.png'}")


def _plot_ab_per_day(profit_matrices: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    days = np.arange(101, 131)
    colors = {"RLS": "#264653", "Bayesian": "#2A9D8F", "FollowerSpecific": "#E76F51"}
    for ax, follower in zip(axes, FOLLOWERS):
        for leader_name in LEADER_NAMES:
            mat = profit_matrices[(leader_name, follower)]
            mean = mat.mean(axis=0)
            ax.plot(days, mean, label=leader_name, color=colors[leader_name], linewidth=1.6)
            ax.fill_between(days, mat.mean(0) - mat.std(0), mat.mean(0) + mat.std(0),
                            color=colors[leader_name], alpha=0.15)
        ax.axvspan(101, 103, color="gray", alpha=0.08, label="Probe (Bayes/FS)")
        ax.axvspan(103, 105, color="gray", alpha=0.04)
        ax.set_title(follower)
        ax.set_xlabel("Day")
        ax.grid(linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Daily profit (£)")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.suptitle("Per-day profit (mean ± std across seeds)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_per_day_profit.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp1_per_day_profit.png'}")


def _plot_outlier_robustness():
    """Mk2 with vs without Day-115 spike — show that gating saves us."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    days = np.arange(101, 131)
    for ax, (leader_name, factory) in zip(axes,
                                          zip(LEADER_NAMES, LEADER_FACTORIES["Mk2"])):
        # With spike
        with_spike = run_seeds(factory, "Mk2", n_seeds=N_SEEDS, inject_spike=True)
        without = run_seeds(factory, "Mk2", n_seeds=N_SEEDS, inject_spike=False)
        ax.plot(days, with_spike["profit_matrix"].mean(0), color="#E63946",
                label=f"With £50 spike on Day 115\n(total £{with_spike['mean_total']:,.0f})", linewidth=1.6)
        ax.plot(days, without["profit_matrix"].mean(0), color="#1D3557",
                label=f"No spike\n(total £{without['mean_total']:,.0f})", linewidth=1.6)
        ax.axvline(115, color="red", linestyle="--", alpha=0.4)
        ax.set_title(f"{leader_name} — Mk2")
        ax.set_xlabel("Day")
        ax.grid(linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Daily profit (£)")
    fig.suptitle("Outlier robustness: Mk2 with a Day-115 £50 spike")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_outlier_robustness.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp1_outlier_robustness.png'}")


def _plot_theta_convergence(theta_matrices: dict):
    """For Mk1: trace of estimated a, b across days — Bayesian has informed prior."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2))
    days = np.arange(101, 131)
    colors = {"RLS": "#264653", "Bayesian": "#2A9D8F", "FollowerSpecific": "#E76F51"}
    truth = DEFAULT_PARAMS["Mk1"]
    for leader_name in LEADER_NAMES:
        a_mat, b_mat = theta_matrices[(leader_name, "Mk1")]
        if a_mat is None:
            continue
        ax_a.plot(days, a_mat.mean(0), label=leader_name, color=colors[leader_name])
        ax_a.fill_between(days, a_mat.mean(0) - a_mat.std(0), a_mat.mean(0) + a_mat.std(0),
                          color=colors[leader_name], alpha=0.15)
        ax_b.plot(days, b_mat.mean(0), label=leader_name, color=colors[leader_name])
        ax_b.fill_between(days, b_mat.mean(0) - b_mat.std(0), b_mat.mean(0) + b_mat.std(0),
                          color=colors[leader_name], alpha=0.15)
    ax_a.axhline(truth[0], color="black", linestyle="--", alpha=0.5, label=f"true a={truth[0]:.2f}")
    ax_b.axhline(truth[1], color="black", linestyle="--", alpha=0.5, label=f"true b={truth[1]:.2f}")
    ax_a.set_title("Estimated a vs day (Mk1)")
    ax_b.set_title("Estimated b vs day (Mk1)")
    for ax in (ax_a, ax_b):
        ax.set_xlabel("Day")
        ax.legend(fontsize=8)
        ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_theta_convergence.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp1_theta_convergence.png'}")


# ─── Experiment 2: λ-sweep (Bayesian) ──────────────────────────────────────────

def experiment_2_lambda_sweep():
    print("\n=== Experiment 2: λ-sweep (Bayesian, fixed λ) ===")
    lambdas = [0.85, 0.90, 0.95, 0.97, 0.99]
    rows = []
    for follower in FOLLOWERS:
        factory_class = LEADER_FACTORIES[follower][1]  # Bayesian
        for lam in lambdas:
            def make_leader(name, engine, lam=lam, F=factory_class):
                return F(name, engine, lam_init=lam, lam_min=lam, lam_max=lam,
                         adaptive_lam=False)
            agg = run_seeds(make_leader, follower, n_seeds=N_SEEDS)
            rows.append({
                "follower": follower,
                "lambda": lam,
                "mean_total": agg["mean_total"],
                "std_total": agg["std_total"],
            })
            print(f"  Bayesian(λ={lam}) vs {follower}: "
                  f"£{agg['mean_total']:>10,.2f} ± {agg['std_total']:>7,.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp2_lambda_sweep.csv", index=False)
    print(f"  → wrote {DATA_DIR / 'exp2_lambda_sweep.csv'}")
    _plot_lambda_heatmap(df)
    return df


def _plot_lambda_heatmap(df: pd.DataFrame):
    pivot = df.pivot(index="follower", columns="lambda", values="mean_total")
    pivot = pivot.loc[list(FOLLOWERS)]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Forgetting factor λ (fixed)")
    ax.set_ylabel("Follower")
    ax.set_title(f"Bayesian leader profit vs λ  (N={N_SEEDS} seeds)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"£{pivot.values[i, j]/1000:.1f}k",
                    ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im, ax=ax, label="Mean total profit (£)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp2_lambda_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp2_lambda_heatmap.png'}")


# ─── Experiment 3: Mk4/5/6 perturbation sweep ──────────────────────────────────

def experiment_3_perturbation():
    print("\n=== Experiment 3: Mk4/5/6 perturbation sweep ===")
    a_shifts = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    b_shifts = np.array([-0.20, -0.10, 0.0, 0.10, 0.20])

    rows = []
    grids = {}  # (leader, follower) -> mean_grid (len(a) × len(b))

    for follower in FOLLOWERS:
        a0, b0, sigma, cap = DEFAULT_PARAMS[follower]
        for leader_name, factory in zip(LEADER_NAMES, LEADER_FACTORIES[follower]):
            grid = np.zeros((len(a_shifts), len(b_shifts)))
            for i, da in enumerate(a_shifts):
                for j, db in enumerate(b_shifts):
                    params = (a0 + da, max(0.0, b0 + db), sigma, cap)
                    agg = run_seeds(factory, follower, n_seeds=N_SEEDS,
                                    params=params, inject_spike=False)
                    grid[i, j] = agg["mean_total"]
                    rows.append({
                        "leader": leader_name,
                        "follower": follower,
                        "a_shift": da,
                        "b_shift": db,
                        "mean_total": agg["mean_total"],
                    })
            grids[(leader_name, follower)] = (grid, a_shifts, b_shifts)
            print(f"  {leader_name:18s} vs {follower}: "
                  f"min £{grid.min():,.0f}, max £{grid.max():,.0f}, "
                  f"degradation @ ±max-shift = {(grid[0,0]+grid[-1,-1])/2/grid[2,2]*100-100:+.1f}%")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp3_perturbation.csv", index=False)
    print(f"  → wrote {DATA_DIR / 'exp3_perturbation.csv'}")
    _plot_perturbation_heatmap(grids)
    return df


def _plot_perturbation_heatmap(grids: dict):
    fig, axes = plt.subplots(len(LEADER_NAMES), len(FOLLOWERS),
                             figsize=(13, 9), sharex=True, sharey=True)
    for r, leader_name in enumerate(LEADER_NAMES):
        for c, follower in enumerate(FOLLOWERS):
            grid, a_shifts, b_shifts = grids[(leader_name, follower)]
            ax = axes[r, c]
            im = ax.imshow(grid, cmap="RdYlGn", aspect="auto",
                           vmin=grid.min(), vmax=grid.max())
            ax.set_xticks(range(len(b_shifts)))
            ax.set_xticklabels([f"{x:+.2f}" for x in b_shifts], fontsize=8)
            ax.set_yticks(range(len(a_shifts)))
            ax.set_yticklabels([f"{x:+.2f}" for x in a_shifts], fontsize=8)
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    ax.text(j, i, f"{grid[i,j]/1000:.1f}",
                            ha="center", va="center", fontsize=7,
                            color="black")
            if r == 0:
                ax.set_title(follower)
            if c == 0:
                ax.set_ylabel(f"{leader_name}\nΔa")
            if r == len(LEADER_NAMES) - 1:
                ax.set_xlabel("Δb")
    fig.suptitle("Hidden-follower (MK4/5/6) robustness:\n"
                 "mean 30-day profit (£k) when probe-fit (a, b) is perturbed")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3_perturbation_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  → wrote {FIG_DIR / 'exp3_perturbation_heatmap.png'}")


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(0)
    plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False,
                          "axes.spines.right": False})

    df1 = experiment_1_ab()
    df2 = experiment_2_lambda_sweep()
    df3 = experiment_3_perturbation()

    # Headline summary
    print("\n" + "=" * 70)
    print("HEADLINE TOTALS  (mean ± std, N={} seeds)".format(N_SEEDS))
    print("=" * 70)
    summary = df1.pivot(index="follower", columns="leader", values="mean_total")
    summary = summary[list(LEADER_NAMES)]
    summary.loc["TOTAL"] = summary.sum(axis=0)
    print(summary.to_string(float_format=lambda x: f"£{x:,.0f}"))
    summary.to_csv(DATA_DIR / "exp1_headline.csv")
    print("\nDone.")
