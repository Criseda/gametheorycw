"""
ROLLING CV OLS LEADER — COLAB SCRIPT
------------------------------------
Copy this whole file into a new code cell in the COMP34612 Colab notebook.

Select by follower:
  - RollingCVOLSMK1Leader for MK1
  - RollingCVOLSMK2Leader for MK2
  - RollingCVOLSMK3Leader for MK3

This is a live rolling OLS strategy with cross-validated window selection.
It is intentionally separate from the Bayesian files so it can be tested as
a clean alternative.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def clip_price(u_l: float, upper_bound: float) -> float:
    return max(1.0, min(upper_bound, u_l))


def demand(u_l: float, u_f: float) -> float:
    return 100 - 5 * u_l + 3 * u_f


def profit(u_l: float, u_f: float) -> float:
    return (u_l - 1.0) * demand(u_l, u_f)


def expected_profit(u_l: float, a: float, b: float) -> float:
    return profit(u_l, a + b * u_l)


def optimal_price(a: float, b: float, upper_bound: float) -> float:
    b = float(np.clip(b, -1.0, 1.55))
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


def robust_history_anchor(follower_name: str, prior_b: float):
    df = load_historical_data(follower_name)
    if len(df) == 0:
        x_mean = 1.8
        y_mean = 2.0
        sigma = 0.5
    else:
        x = df["Leader's Price"].values.astype(float)
        y = df["Follower's Price"].values.astype(float)
        y_med = np.median(y)
        mad = np.median(np.abs(y - y_med))
        keep = np.abs(y - y_med) < (5 * mad + 1e-6)
        x_mean = float(np.mean(x[keep]))
        y_mean = float(np.mean(y[keep]))
        sigma = max(float(np.std(y[keep])), 0.08)

    prior_a = y_mean - prior_b * x_mean
    theta = np.array([[prior_a], [prior_b]])
    return theta, x_mean, y_mean, sigma


class _RollingCVOLSMixin:
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    unbound_cap = 24.0
    prior_b = 0.2
    prior_strength = 0.35
    ridge = 0.05
    windows = (3, 5, 8, 12, 20, 25)
    cv_recent = 12
    probe_offsets = (0.0, 1.0, -0.5)
    slope_clip = (-0.8, 1.25)
    outlier_gate = 4.0
    max_step = 2.0
    risk_weight = 0.04
    candidate_radius = 1.0
    candidate_step = 0.15

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.x_anchor = 1.8
        self.y_anchor = 2.0
        self.sigma = 0.5
        self.live = []
        self.selected_window = None
        self.last_price = None

    def start_simulation(self):
        self.theta_prior, self.x_anchor, self.y_anchor, self.sigma = robust_history_anchor(
            self.follower_for_prior,
            self.prior_b,
        )
        self.theta = self.theta_prior.copy()
        self.live = []
        self.selected_window = None
        self.last_price = None

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _upper(self):
        if np.isfinite(self.upper_bound):
            return self.upper_bound
        return self.unbound_cap

    def _fit_theta(self, obs):
        if len(obs) == 0:
            return self.theta_prior.copy()

        X = np.array([[1.0, u_l] for u_l, _ in obs], dtype=float)
        y = np.array([u_f for _, u_f in obs], dtype=float).reshape(-1, 1)

        # Ridge toward the robust historical anchor. This keeps early rolling
        # OLS from exploding before enough live price variation exists.
        xtx = X.T @ X
        xty = X.T @ y
        prior_prec = np.diag([self.prior_strength, self.prior_strength])
        lhs = xtx + prior_prec + np.eye(2) * self.ridge
        rhs = xty + prior_prec @ self.theta_prior

        theta = np.linalg.solve(lhs, rhs)
        theta[1, 0] = float(np.clip(theta[1, 0], self.slope_clip[0], self.slope_clip[1]))
        return theta

    def _cv_score_window(self, window):
        n = len(self.live)
        if n < 4:
            return 0.0

        start = max(2, n - self.cv_recent)
        errors = []
        weights = []
        for idx in range(start, n):
            train = self.live[:idx]
            train = train[-window:]
            theta = self._fit_theta(train)
            u_l, u_f = self.live[idx]
            pred = theta[0, 0] + theta[1, 0] * u_l
            err = u_f - pred
            errors.append(err * err)
            weights.append(1.12 ** (idx - start))

        if not errors:
            return 0.0
        score = float(np.average(errors, weights=weights))
        if window > n:
            score += 0.03 * (window - n)
        return score

    def _select_window(self):
        if len(self.live) < 4:
            self.selected_window = min(self.windows)
            return self.selected_window

        best_window = min(self.windows, key=self._cv_score_window)
        self.selected_window = best_window
        return best_window

    def _update_model(self):
        window = self._select_window()
        self.theta = self._fit_theta(self.live[-window:])

        if len(self.live) >= 3:
            X = np.array([[1.0, u_l] for u_l, _ in self.live[-window:]], dtype=float)
            y = np.array([u_f for _, u_f in self.live[-window:]], dtype=float)
            residuals = y - (X @ self.theta).flatten()
            med = np.median(residuals)
            mad = np.median(np.abs(residuals - med))
            robust_sigma = 1.4826 * mad if mad > 1e-9 else np.std(residuals)
            self.sigma = max(float(0.8 * self.sigma + 0.2 * robust_sigma), 0.08)

    def _accept_observation(self, u_l, u_f):
        if len(self.live) < 4:
            return True
        pred = self.theta[0, 0] + self.theta[1, 0] * u_l
        err = abs(u_f - pred)
        return err <= max(self.outlier_gate * self.sigma, 1.5)

    def _update_from_previous_day(self, date: int):
        if date <= 101:
            return
        prev = self.get_price_from_date(date - 1)
        if prev is None:
            return
        u_l, u_f = float(prev[0]), float(prev[1])
        if not np.isfinite(u_l) or not np.isfinite(u_f):
            return
        if self._accept_observation(u_l, u_f):
            self.live.append((u_l, u_f))
            self._update_model()

    def _candidate_prices(self):
        opt = optimal_price(self.theta[0, 0], self.theta[1, 0], self._upper())
        upper = self._upper()
        lo = clip_price(opt - self.candidate_radius, upper)
        hi = clip_price(opt + self.candidate_radius, upper)

        if self.last_price is not None and len(self.live) >= len(self.probe_offsets):
            lo = max(lo, self.last_price - self.max_step)
            hi = min(hi, self.last_price + self.max_step)

        if hi < lo:
            lo, hi = hi, lo
        n = max(3, int(round((hi - lo) / self.candidate_step)) + 1)
        grid = list(np.linspace(lo, hi, n))
        grid.extend([opt, opt - 0.5, opt + 0.5])
        return sorted(set(round(clip_price(float(p), upper), 6) for p in grid))

    def _score_price(self, price):
        a, b = self.theta[0, 0], self.theta[1, 0]
        base_profit = expected_profit(price, a, b)
        # Penalise fragile high prices when the live rolling model is noisy.
        risk = self.risk_weight * max(price - 1.0, 0.0) * self.sigma
        pred_demand = demand(price, a + b * price)
        if pred_demand < 5.0:
            risk += (5.0 - pred_demand) ** 2
        return base_profit - risk

    def _exploit_price(self):
        candidates = self._candidate_prices()
        price = max(candidates, key=self._score_price)
        return clip_price(float(price), self._upper())

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)

        if 101 <= date <= 100 + len(self.probe_offsets):
            base = optimal_price(self.theta_prior[0, 0], self.theta_prior[1, 0], self._upper())
            price = clip_price(base + self.probe_offsets[date - 101], self._upper())
        else:
            price = self._exploit_price()

        self.last_price = price
        return price


class RollingCVOLSMK1Leader(_RollingCVOLSMixin, Leader):
    """
    Rolling CV OLS tuned for MK1.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    unbound_cap = 24.0
    prior_b = 0.40
    prior_strength = 0.55
    ridge = 0.08
    windows = (3, 5, 8, 12, 20, 25)
    probe_offsets = (0.0, 0.25)
    slope_clip = (-0.5, 1.2)
    outlier_gate = 4.5
    max_step = 1.0
    risk_weight = 0.02
    candidate_radius = 0.7
    candidate_step = 0.10


class RollingCVOLSMK2Leader(_RollingCVOLSMixin, Leader):
    """
    Rolling CV OLS tuned for MK2.
    """
    follower_for_prior = "Mk2"
    upper_bound = float("inf")
    unbound_cap = 30.0
    prior_b = 0.12
    prior_strength = 0.18
    ridge = 0.03
    windows = (3, 4, 5, 8, 12, 20, 25)
    cv_recent = 10
    probe_offsets = (0.0, 4.0, -1.5)
    slope_clip = (-1.0, 1.55)
    outlier_gate = 3.5
    max_step = 2.5
    risk_weight = 0.015
    candidate_radius = 2.0
    candidate_step = 0.20


class RollingCVOLSMK3Leader(_RollingCVOLSMixin, Leader):
    """
    Rolling CV OLS tuned for MK3.
    """
    follower_for_prior = "Mk3"
    upper_bound = 15.0
    prior_b = 0.00
    prior_strength = 0.65
    ridge = 0.08
    windows = (3, 5, 8, 12, 20, 25)
    probe_offsets = (0.0, 1.0, -0.5)
    slope_clip = (-0.5, 0.8)
    outlier_gate = 4.0
    max_step = 1.0
    risk_weight = 0.03
    candidate_radius = 0.55
    candidate_step = 0.10
