"""
PROFIT-AWARE BAYESIAN LEADER — COLAB SCRIPT
-------------------------------------------
Copy this whole file into a new code cell in the COMP34612 Colab notebook.

Use the classes by follower:
  - ProfitBayesianMK1Leader for MK1
  - ProfitBayesianMK2Leader for MK2
  - ProfitBayesianMK3Leader for MK3

This keeps the Bayesian/RLS modelling family, but changes action selection:
  - deterministic low-cost probes;
  - robust Bayesian linear refits after each day;
  - candidate prices are scored by expected profit, posterior risk, demand
    fragility, and nearby realised live profits.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def clip_price(u_l: float, upper_bound: float) -> float:
    return max(1.0, min(upper_bound, u_l))


def demand(u_l: float, u_f: float) -> float:
    return 100 - 5 * u_l + 3 * u_f


def realised_profit(u_l: float, u_f: float) -> float:
    return (u_l - 1.0) * demand(u_l, u_f)


def expected_profit(u_l: float, a: float, b: float) -> float:
    return realised_profit(u_l, a + b * u_l)


def optimal_price(a: float, b: float, upper_bound: float) -> float:
    b = float(np.clip(b, -0.9, 1.35))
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


def robust_history(follower_name: str, prior_b: float, anchor_intercept: bool):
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
        sigma = max(float(np.std(y[keep])), 0.07)

    if anchor_intercept:
        prior_a = y_mean - prior_b * x_mean
    else:
        prior_a = y_mean
    return np.array([[prior_a], [prior_b]]), sigma


class _ProfitBayesMixin:
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.3
    prior_a_sd = 1.2
    prior_b_sd = 0.25
    probe_offsets = (0.0, 2.0, -1.0)
    unbound_cap = 24.0
    anchor_intercept = True
    risk_weight = 0.12
    local_weight = 0.04
    candidate_radius = 2.0
    candidate_step = 0.25
    outlier_gate = 4.0
    min_obs_sigma = 0.18
    exploit_after = 104

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.posterior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        self.sigma = 0.5
        self.observations = []
        self.accepted_profits = []
        self.n_obs = 0

    def start_simulation(self):
        self.theta_prior, self.sigma = robust_history(
            self.follower_for_prior,
            self.prior_b,
            self.anchor_intercept,
        )
        self.theta = self.theta_prior.copy()
        self.posterior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        self.observations = []
        self.accepted_profits = []
        self.n_obs = 0

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _upper(self):
        if np.isfinite(self.upper_bound):
            return self.upper_bound
        if self.n_obs >= 5 and self.theta[1, 0] > 0.50:
            return 28.0
        return self.unbound_cap

    def _mean_opt(self):
        return optimal_price(self.theta[0, 0], self.theta[1, 0], self._upper())

    def _accept_observation(self, u_l, u_f):
        if self.n_obs < 4:
            return True
        x = np.array([[1.0], [u_l]])
        pred = float((self.theta.T @ x)[0, 0])
        pred_var = self.sigma ** 2 * (1.0 + (x.T @ self.posterior_cov @ x)[0, 0])
        pred_std = max(float(np.sqrt(max(pred_var, 0.0))), 0.25)
        return abs(u_f - pred) <= max(self.outlier_gate * pred_std, 1.5)

    def _refit_posterior(self):
        prior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        prior_prec = np.linalg.inv(prior_cov)

        if not self.observations:
            self.theta = self.theta_prior.copy()
            self.posterior_cov = prior_cov
            return

        X = np.array([[1.0, u_l] for u_l, _ in self.observations], dtype=float)
        y = np.array([u_f for _, u_f in self.observations], dtype=float).reshape(-1, 1)
        obs_var = max(self.sigma, self.min_obs_sigma) ** 2
        obs_prec = 1.0 / obs_var

        cov_inv = prior_prec + obs_prec * (X.T @ X)
        cov = np.linalg.inv(cov_inv + np.eye(2) * 1e-8)
        mean = cov @ (prior_prec @ self.theta_prior + obs_prec * (X.T @ y))
        mean[1, 0] = float(np.clip(mean[1, 0], -0.9, 1.35))

        self.theta = mean
        self.posterior_cov = cov

        residuals = y.flatten() - (X @ self.theta).flatten()
        if len(residuals) >= 2:
            med = np.median(residuals)
            mad = np.median(np.abs(residuals - med))
            robust_sigma = 1.4826 * mad if mad > 1e-9 else np.std(residuals)
            self.sigma = max(float(0.85 * self.sigma + 0.15 * robust_sigma), 0.07)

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
            self.observations.append((u_l, u_f))
            self.accepted_profits.append((u_l, realised_profit(u_l, u_f)))
            self.n_obs += 1
            self._refit_posterior()

    def _local_profit_bonus(self, price: float):
        if not self.accepted_profits:
            return 0.0
        bonus = 0.0
        weight_sum = 0.0
        for seen_price, profit in self.accepted_profits[-12:]:
            dist = abs(price - seen_price)
            if dist <= 1.5:
                w = np.exp(-(dist ** 2) / 0.72)
                bonus += w * profit
                weight_sum += w
        if weight_sum == 0.0:
            return 0.0
        model_profit = expected_profit(price, self.theta[0, 0], self.theta[1, 0])
        return (bonus / weight_sum) - model_profit

    def _candidate_prices(self):
        opt = self._mean_opt()
        upper = self._upper()
        lo = clip_price(opt - self.candidate_radius, upper)
        hi = clip_price(opt + self.candidate_radius, upper)
        n = max(3, int(round((hi - lo) / self.candidate_step)) + 1)
        grid = np.linspace(lo, hi, n)
        extras = [opt, opt - 0.5, opt + 0.5, opt - 1.0, opt + 1.0]
        if self.accepted_profits:
            best_seen = max(self.accepted_profits, key=lambda item: item[1])[0]
            extras.extend([best_seen, 0.5 * best_seen + 0.5 * opt])
        all_prices = [clip_price(float(p), upper) for p in list(grid) + extras]
        return sorted(set(round(p, 6) for p in all_prices))

    def _score_price(self, price: float):
        a, b = self.theta[0, 0], self.theta[1, 0]
        pred_follower = a + b * price
        pred_demand = demand(price, pred_follower)
        base_profit = (price - 1.0) * pred_demand

        x = np.array([[1.0], [price]])
        pred_std = self.sigma * np.sqrt(max(1.0 + (x.T @ self.posterior_cov @ x)[0, 0], 1.0))
        profit_risk = 3.0 * max(price - 1.0, 0.0) * pred_std
        demand_penalty = 0.0
        if pred_demand < 8.0:
            demand_penalty = (8.0 - pred_demand) ** 2

        local_bonus = self._local_profit_bonus(price)
        return base_profit - self.risk_weight * profit_risk - demand_penalty + self.local_weight * local_bonus

    def _profit_aware_price(self):
        candidates = self._candidate_prices()
        best = max(candidates, key=self._score_price)
        return clip_price(float(best), self._upper())

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)

        if 101 <= date <= 100 + len(self.probe_offsets):
            base = self._mean_opt()
            return clip_price(base + self.probe_offsets[date - 101], self._upper())

        return self._profit_aware_price()


class ProfitBayesianMK1Leader(_ProfitBayesMixin, Leader):
    """
    MK1-tuned Bayesian leader: keeps the strong Bayesian prior but reduces
    probe cost and exploits deterministically.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.4
    prior_a_sd = 1.0
    prior_b_sd = 0.35
    probe_offsets = (0.0, 1.5, -0.75)
    unbound_cap = 24.0
    anchor_intercept = False
    risk_weight = 0.06
    local_weight = 0.02
    candidate_radius = 1.2
    candidate_step = 0.20
    outlier_gate = 4.5
    min_obs_sigma = 0.16


class ProfitBayesianMK2Leader(_ProfitBayesMixin, Leader):
    """
    MK2-tuned Bayesian leader: stronger live adaptation and outlier rejection.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    prior_a_sd = 1.5
    prior_b_sd = 0.25
    probe_offsets = (0.0, 3.0, -2.5)
    unbound_cap = 24.0
    anchor_intercept = True
    risk_weight = 0.10
    local_weight = 0.05
    candidate_radius = 2.0
    candidate_step = 0.25
    outlier_gate = 3.6
    min_obs_sigma = 0.18


class ProfitBayesianMK3Leader(_ProfitBayesMixin, Leader):
    """
    MK3-tuned bounded Bayesian leader: cheap probes and bounded local search.
    """
    follower_for_prior = "Mk3"
    upper_bound = 15.0
    prior_b = 0.0
    prior_a_sd = 0.7
    prior_b_sd = 0.08
    probe_offsets = (0.0, 1.5, -1.0)
    anchor_intercept = True
    risk_weight = 0.08
    local_weight = 0.04
    candidate_radius = 1.0
    candidate_step = 0.15
    outlier_gate = 4.0
    min_obs_sigma = 0.12
