"""
Reusable simulation harness shared across experiments.

Replays the probe-discovered linear reaction functions with calibrated noise.
Optionally injects a Day-115 spike for Mk2 to validate outlier robustness.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.utils import profit  # noqa: E402


# Probe-discovered parameters (a, b, noise_std, upper_bound)
DEFAULT_PARAMS = {
    "Mk1": (2.02, 0.75, 0.20, float("inf")),
    "Mk2": (1.63, 0.81, 0.30, float("inf")),
    "Mk3": (1.92, 0.04, 0.07, 15.0),
}


class MockEngine:
    """
    Mocks the obfuscated PyArmor engine. Reaction follows u_F = a + b*u_L + N(0, sigma).
    A Day-115 spike (Mk2 only) injects an outlier when enabled.
    """
    def __init__(self, follower_name: str, params=None,
                 inject_spike: bool = True, spike_day: int = 115,
                 spike_value: float = 50.0, rng: np.random.Generator | None = None):
        self.follower_name = follower_name
        self.params = params if params is not None else DEFAULT_PARAMS[follower_name]
        self.inject_spike = inject_spike
        self.spike_day = spike_day
        self.spike_value = spike_value
        self.rng = rng if rng is not None else np.random.default_rng()
        self.history: dict[int, tuple[float, float]] = {}

    def exposed_get_price(self, date: int):
        return self.history.get(date, None)

    def react(self, u_L: float, date: int) -> float:
        a, b, noise_std, cap = self.params
        if self.inject_spike and self.follower_name == "Mk2" and date == self.spike_day:
            return float(self.spike_value)
        u_F = a + b * u_L + self.rng.normal(0.0, noise_std)
        return float(np.clip(u_F, 1.0, cap))


def run_one_simulation(leader_factory, follower_name: str,
                       seed: int = 0,
                       params=None,
                       inject_spike: bool = True) -> dict:
    """
    Run a single 30-day simulation (days 101..130) for a leader_factory(name, engine).
    Returns dict with total_profit, per-day arrays, and final theta.
    """
    rng = np.random.default_rng(seed)
    engine = MockEngine(follower_name=follower_name, params=params,
                        inject_spike=inject_spike, rng=rng)
    leader = leader_factory(f"L_{follower_name}", engine)
    leader.start_simulation()

    days, u_ls, u_fs, profits = [], [], [], []
    theta_a, theta_b = [], []

    for date in range(101, 131):
        u_l = leader.new_price(date)
        u_f = engine.react(u_l, date)
        engine.history[date] = (u_l, u_f)
        days.append(date)
        u_ls.append(u_l)
        u_fs.append(u_f)
        profits.append(profit(u_l, u_f))
        if hasattr(leader, "theta"):
            theta_a.append(float(leader.theta[0, 0]))
            theta_b.append(float(leader.theta[1, 0]))

    leader.end_simulation()

    return {
        "follower": follower_name,
        "total_profit": float(sum(profits)),
        "days": np.array(days),
        "u_l": np.array(u_ls),
        "u_f": np.array(u_fs),
        "profits": np.array(profits),
        "theta_a": np.array(theta_a),
        "theta_b": np.array(theta_b),
    }


def run_seeds(leader_factory, follower_name: str, n_seeds: int = 30,
              base_seed: int = 0, params=None, inject_spike: bool = True) -> dict:
    """
    Run n_seeds simulations and aggregate. Returns mean/std totals plus
    full per-day matrices (n_seeds × 30) for downstream plots.
    """
    totals = []
    profit_matrix = []
    theta_a_matrix = []
    theta_b_matrix = []
    for s in range(n_seeds):
        out = run_one_simulation(leader_factory, follower_name,
                                  seed=base_seed + s,
                                  params=params,
                                  inject_spike=inject_spike)
        totals.append(out["total_profit"])
        profit_matrix.append(out["profits"])
        if out["theta_a"].size > 0:
            theta_a_matrix.append(out["theta_a"])
            theta_b_matrix.append(out["theta_b"])

    totals = np.array(totals)
    profit_matrix = np.array(profit_matrix)
    return {
        "follower": follower_name,
        "n_seeds": n_seeds,
        "mean_total": float(totals.mean()),
        "std_total": float(totals.std()),
        "totals": totals,
        "profit_matrix": profit_matrix,
        "theta_a_matrix": np.array(theta_a_matrix) if theta_a_matrix else None,
        "theta_b_matrix": np.array(theta_b_matrix) if theta_b_matrix else None,
        "days": np.arange(101, 131),
    }
