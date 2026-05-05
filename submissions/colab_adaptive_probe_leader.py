"""
ADAPTIVE PROBE LEADER — COLAB SCRIPT
------------------------------------
Copy this whole file into a new code cell in the COMP34612 Colab notebook.

Select "AdaptiveProbeLeaderUnbound" for Mk1/Mk2 and likely Mk4/Mk5.
Select "AdaptiveProbeLeaderBound" for Mk3 and likely Mk6.

Idea:
  - Use the historical follower mean at the historical leader price as an anchor.
  - Run a short high/low probe to identify the follower reaction slope.
  - Refit a small Bayesian/ridge linear model after each new observation.
  - Reject late outliers, and cap unbounded prices softly to avoid one bad slope
    estimate causing catastrophic negative demand.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def clip_price(u_l: float, upper_bound: float) -> float:
    return max(1.0, min(upper_bound, u_l))


def optimal_price(a: float, b: float, upper_bound: float) -> float:
    """
    Optimise (u_L - 1) * (100 - 5*u_L + 3*(a + b*u_L)).
    """
    b = float(np.clip(b, -0.8, 1.25))
    A = 100 + 3 * a
    B = 3 * b - 5
    if B >= 0:
        return clip_price(1.0, upper_bound)
    return clip_price((B - A) / (2 * B), upper_bound)


def load_historical_data(follower_name: str) -> pd.DataFrame:
    for path in [Path("data.xlsx"), Path("COMP34612_Student/data.xlsx")]:
        if path.exists():
            try:
                return pd.read_excel(path, sheet_name=f"Follower_{follower_name}")
            except Exception:
                pass
    return pd.DataFrame()


def robust_history_summary(follower_name: str, prior_b: float):
    df = load_historical_data(follower_name)
    if len(df) == 0:
        x_mean = 1.8
        y_mean = 2.0
        sigma = 0.5
    else:
        x = df["Leader's Price"].values.astype(float)
        y = df["Follower's Price"].values.astype(float)
        y_median = np.median(y)
        mad = np.median(np.abs(y - y_median))
        keep = np.abs(y - y_median) < (5 * mad + 1e-6)
        x_clean = x[keep]
        y_clean = y[keep]
        x_mean = float(np.mean(x_clean))
        y_mean = float(np.mean(y_clean))
        sigma = max(float(np.std(y_clean)), 0.08)

    prior_a = y_mean - prior_b * x_mean
    return prior_a, prior_b, sigma


class _AdaptiveProbeBase:
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    b_sd = 0.42
    a_sd = 1.5
    exploration_offsets = (0.0, 5.0, -3.5)
    soft_unbound_cap = 24.0

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.sigma = 0.5
        self.observations = []
        self.recent_errors = []

    def start_simulation(self):
        a0, b0, sigma = robust_history_summary(self.follower_for_prior, self.prior_b)
        self.theta_prior = np.array([[a0], [b0]])
        self.theta = self.theta_prior.copy()
        self.sigma = sigma
        self.observations = []
        self.recent_errors = []

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _action_upper(self) -> float:
        if np.isfinite(self.upper_bound):
            return self.upper_bound

        b = self.theta[1, 0]
        if len(self.observations) >= 5 and b > 0.45:
            return 28.0
        return self.soft_unbound_cap

    def _current_optimal(self) -> float:
        a, b = self.theta[0, 0], self.theta[1, 0]
        return optimal_price(a, b, self._action_upper())

    def _planned_probe_price(self, date: int) -> float:
        base = self._current_optimal()
        offset = self.exploration_offsets[date - 101]
        return clip_price(base + offset, self._action_upper())

    def _maybe_accept(self, u_l: float, u_f: float) -> bool:
        if len(self.observations) < 4:
            return True
        x = np.array([[1.0], [u_l]])
        pred = float((self.theta.T @ x)[0, 0])
        err = abs(u_f - pred)
        gate = max(4.0 * self.sigma, 1.5)
        return err <= gate

    def _refit(self):
        if not self.observations:
            self.theta = self.theta_prior.copy()
            return

        X = np.array([[1.0, u_l] for u_l, _ in self.observations], dtype=float)
        y = np.array([u_f for _, u_f in self.observations], dtype=float).reshape(-1, 1)

        obs_var = max(self.sigma, 0.18) ** 2
        prior_prec = np.diag([1.0 / (self.a_sd ** 2), 1.0 / (self.b_sd ** 2)])
        obs_prec = 1.0 / obs_var
        lhs = prior_prec + obs_prec * (X.T @ X)
        rhs = prior_prec @ self.theta_prior + obs_prec * (X.T @ y)
        theta = np.linalg.solve(lhs + np.eye(2) * 1e-8, rhs)
        theta[1, 0] = float(np.clip(theta[1, 0], -0.8, 1.25))
        self.theta = theta

        residuals = y.flatten() - (X @ self.theta).flatten()
        if len(residuals) >= 2:
            med = np.median(residuals)
            mad = np.median(np.abs(residuals - med))
            robust_sigma = 1.4826 * mad if mad > 1e-9 else np.std(residuals)
            self.sigma = max(float(0.8 * self.sigma + 0.2 * robust_sigma), 0.08)

    def _update_from_previous_day(self, date: int):
        if date <= 101:
            return
        prev = self.get_price_from_date(date - 1)
        if prev is None:
            return
        u_l, u_f = float(prev[0]), float(prev[1])
        if not np.isfinite(u_l) or not np.isfinite(u_f):
            return
        if self._maybe_accept(u_l, u_f):
            self.observations.append((u_l, u_f))
            self._refit()

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)

        if 101 <= date <= 103:
            return self._planned_probe_price(date)

        price = self._current_optimal()
        if date in (104, 105) and np.isfinite(self.upper_bound):
            # Keep bounded followers near the known safe optimum after probing.
            price = min(price, 12.5)
        return clip_price(price, self._action_upper())


class AdaptiveProbeLeaderUnbound(_AdaptiveProbeBase, Leader):
    """
    Hybrid probe/posterior leader for unbounded followers.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    b_sd = 0.25
    a_sd = 1.5
    exploration_offsets = (0.0, 3.0, -2.5)
    soft_unbound_cap = 24.0


class AdaptiveProbeLeaderBound(_AdaptiveProbeBase, Leader):
    """
    Hybrid probe/posterior leader for bounded followers.
    """
    follower_for_prior = "Mk3"
    upper_bound = 15.0
    prior_b = 0.0
    b_sd = 0.08
    a_sd = 0.7
    exploration_offsets = (0.0, 2.0, -1.5)
