"""
CHAMPION PORTFOLIO LEADER — COLAB SCRIPT
----------------------------------------
Copy this whole file into a new code cell in the COMP34612 Colab notebook.

Use the classes by follower:
  - ChampionMK1Bayesian for MK1
  - ChampionMK2AdaptiveProbe for MK2
  - ChampionMK3ThompsonBayes for MK3

This is a portfolio, not one universal strategy. It combines the best actual
Colab result seen for each known follower:
  Bayesian MK1 + Adaptive Probe MK2 + Thompson Bayesian MK3.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def clip_price(u_l: float, upper_bound: float) -> float:
    return max(1.0, min(upper_bound, u_l))


def optimal_price(a: float, b: float, upper_bound: float) -> float:
    b = float(np.clip(b, -0.8, 1.25))
    A = 100 + 3 * a
    B = 3 * b - 5
    if B >= 0:
        return clip_price(1.0, upper_bound)
    return clip_price((B - A) / (2 * B), upper_bound)


def expected_profit(u_l: float, a: float, b: float) -> float:
    u_f = a + b * u_l
    return (u_l - 1.0) * (100 - 5 * u_l + 3 * u_f)


def load_historical_data(follower_name: str) -> pd.DataFrame:
    for path in [Path("data.xlsx"), Path("COMP34612_Student/data.xlsx")]:
        if path.exists():
            try:
                return pd.read_excel(path, sheet_name=f"Follower_{follower_name}")
            except Exception:
                pass
    return pd.DataFrame()


def robust_y_summary(follower_name: str):
    df = load_historical_data(follower_name)
    if len(df) == 0:
        return 2.0, 1.0

    y = df["Follower's Price"].values.astype(float)
    median_y = np.median(y)
    mad = np.median(np.abs(y - median_y))
    y_clean = y[np.abs(y - median_y) < (5 * mad + 1e-6)]
    return float(np.mean(y_clean)), max(float(np.std(y_clean)), 0.05)


def anchored_prior(follower_name: str, prior_b: float):
    df = load_historical_data(follower_name)
    if len(df) == 0:
        x_mean = 1.8
        y_mean = 2.0
        sigma = 0.5
    else:
        x = df["Leader's Price"].values.astype(float)
        y = df["Follower's Price"].values.astype(float)
        med = np.median(y)
        mad = np.median(np.abs(y - med))
        keep = np.abs(y - med) < (5 * mad + 1e-6)
        x_mean = float(np.mean(x[keep]))
        y_mean = float(np.mean(y[keep]))
        sigma = max(float(np.std(y[keep])), 0.08)

    return np.array([[y_mean - prior_b * x_mean], [prior_b]]), sigma


class ChampionMK1Bayesian(Leader):
    """
    Original Bayesian unbounded leader, kept because it is best on actual MK1.
    """
    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta = np.zeros((2, 1))
        self.P = np.eye(2) * 10.0
        self.sigma = 1.0
        self.n_obs = 0
        self.lam = 0.97
        self.recent_errors = []

    def start_simulation(self):
        a_init, sigma_init = robust_y_summary("Mk1")
        self.theta = np.array([[a_init], [0.4]])
        self.P = np.array([[1.0, 0.0], [0.0, 2.0]])
        self.sigma = sigma_init

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _update(self, u_l, u_f):
        x = np.array([[1.0], [u_l]])
        pred = (self.theta.T @ x)[0, 0]
        error = u_f - pred
        pred_var = self.sigma ** 2 * (1.0 + (x.T @ self.P @ x)[0, 0])
        pred_std = max(np.sqrt(pred_var), 0.1)
        if self.n_obs > 3 and abs(error) > 4.0 * pred_std:
            return

        num = self.P @ x @ x.T @ self.P
        den = self.lam + (x.T @ self.P @ x)[0, 0]
        self.P = (1.0 / self.lam) * (self.P - num / den)
        self.theta = self.theta + self.P @ x * error
        self.sigma = max(0.9 * self.sigma + 0.1 * abs(error), 0.05)

        self.recent_errors.append(abs(error))
        if len(self.recent_errors) > 10:
            self.recent_errors.pop(0)
        self.n_obs += 1

        if len(self.recent_errors) >= 3:
            recent_mean = np.mean(self.recent_errors[-5:])
            if recent_mean > 2.0 * self.sigma:
                self.lam = max(self.lam - 0.02, 0.88)
            elif recent_mean < 0.5 * self.sigma:
                self.lam = min(self.lam + 0.01, 0.99)

    def new_price(self, date: int) -> float:
        if date > 101:
            prev = self.get_price_from_date(date - 1)
            if prev is not None:
                self._update(prev[0], prev[1])

        a, b = self.theta[0, 0], self.theta[1, 0]
        opt = optimal_price(a, b, float("inf"))
        if date == 101:
            return clip_price(opt, float("inf"))
        if date == 102:
            return clip_price(opt + 4.0, float("inf"))
        if date == 103:
            return clip_price(opt - 3.0, float("inf"))
        return opt


class _AdaptiveProbeMixin:
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    b_sd = 0.25
    a_sd = 1.5
    exploration_offsets = (0.0, 3.0, -2.5)
    soft_unbound_cap = 24.0

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.sigma = 0.5
        self.observations = []

    def start_simulation(self):
        self.theta_prior, self.sigma = anchored_prior(self.follower_for_prior, self.prior_b)
        self.theta = self.theta_prior.copy()
        self.observations = []

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _upper(self):
        if np.isfinite(self.upper_bound):
            return self.upper_bound
        if len(self.observations) >= 5 and self.theta[1, 0] > 0.45:
            return 28.0
        return self.soft_unbound_cap

    def _current_optimal(self):
        return optimal_price(self.theta[0, 0], self.theta[1, 0], self._upper())

    def _accept(self, u_l, u_f):
        if len(self.observations) < 4:
            return True
        pred = self.theta[0, 0] + self.theta[1, 0] * u_l
        return abs(u_f - pred) <= max(4.0 * self.sigma, 1.5)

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
        if np.isfinite(u_l) and np.isfinite(u_f) and self._accept(u_l, u_f):
            self.observations.append((u_l, u_f))
            self._refit()

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)
        if 101 <= date <= 103:
            base = self._current_optimal()
            return clip_price(base + self.exploration_offsets[date - 101], self._upper())
        return clip_price(self._current_optimal(), self._upper())


class ChampionMK2AdaptiveProbe(_AdaptiveProbeMixin, Leader):
    """
    Adaptive Probe leader, kept because it is best on actual MK2.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    b_sd = 0.25
    a_sd = 1.5
    exploration_offsets = (0.0, 3.0, -2.5)
    soft_unbound_cap = 24.0


class _ThompsonBoundMixin:
    follower_for_prior = "Mk3"
    upper_bound = 15.0
    prior_b = 0.0
    prior_a_sd = 0.7
    prior_b_sd = 0.08
    probe_offsets = (0.0, 2.0, -1.5)
    trust_radius = 0.8
    sample_temp = 0.22

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.posterior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        self.sigma = 0.5
        self.observations = []
        self.n_obs = 0

    def start_simulation(self):
        self.theta_prior, self.sigma = anchored_prior(self.follower_for_prior, self.prior_b)
        self.theta = self.theta_prior.copy()
        self.posterior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        self.observations = []
        self.n_obs = 0

    def end_simulation(self):
        pass

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _mean_price(self):
        return optimal_price(self.theta[0, 0], self.theta[1, 0], self.upper_bound)

    def _accept(self, u_l, u_f):
        if self.n_obs < 4:
            return True
        pred = self.theta[0, 0] + self.theta[1, 0] * u_l
        return abs(u_f - pred) <= max(4.0 * self.sigma, 1.5)

    def _refit(self):
        prior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        prior_prec = np.linalg.inv(prior_cov)
        if not self.observations:
            self.theta = self.theta_prior.copy()
            self.posterior_cov = prior_cov
            return

        X = np.array([[1.0, u_l] for u_l, _ in self.observations], dtype=float)
        y = np.array([u_f for _, u_f in self.observations], dtype=float).reshape(-1, 1)
        obs_var = max(self.sigma, 0.18) ** 2
        obs_prec = 1.0 / obs_var
        cov_inv = prior_prec + obs_prec * (X.T @ X)
        cov = np.linalg.inv(cov_inv + np.eye(2) * 1e-8)
        mean = cov @ (prior_prec @ self.theta_prior + obs_prec * (X.T @ y))
        mean[1, 0] = float(np.clip(mean[1, 0], -0.8, 1.25))
        self.theta = mean
        self.posterior_cov = cov

        residuals = y.flatten() - (X @ self.theta).flatten()
        if len(residuals) >= 2:
            med = np.median(residuals)
            mad = np.median(np.abs(residuals - med))
            robust_sigma = 1.4826 * mad if mad > 1e-9 else np.std(residuals)
            self.sigma = max(float(0.85 * self.sigma + 0.15 * robust_sigma), 0.08)

    def _update_from_previous_day(self, date: int):
        if date <= 101:
            return
        prev = self.get_price_from_date(date - 1)
        if prev is None:
            return
        u_l, u_f = float(prev[0]), float(prev[1])
        if np.isfinite(u_l) and np.isfinite(u_f) and self._accept(u_l, u_f):
            self.observations.append((u_l, u_f))
            self.n_obs += 1
            self._refit()

    def _sample_price(self, date: int):
        mean_price = self._mean_price()
        temp = self.sample_temp
        if date >= 112:
            temp *= 0.55
        if date >= 122:
            temp *= 0.30

        cov = self.posterior_cov * max(temp, 0.05) + np.eye(2) * 1e-8
        sample = np.random.multivariate_normal(self.theta.flatten(), cov).reshape(2, 1)
        sample[1, 0] = float(np.clip(sample[1, 0], -0.8, 1.25))
        sampled_price = optimal_price(sample[0, 0], sample[1, 0], self.upper_bound)

        radius = self.trust_radius * (1.4 if self.n_obs < 6 else 1.0)
        if date >= 118:
            radius *= 0.7
        sampled_price = min(max(sampled_price, mean_price - radius), mean_price + radius)

        mean_profit = expected_profit(mean_price, self.theta[0, 0], self.theta[1, 0])
        sampled_profit = expected_profit(sampled_price, self.theta[0, 0], self.theta[1, 0])
        if sampled_profit < mean_profit - 6.0:
            return mean_price
        return clip_price(sampled_price, self.upper_bound)

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)
        if 101 <= date <= 103:
            return clip_price(self._mean_price() + self.probe_offsets[date - 101], self.upper_bound)
        return self._sample_price(date)


class ChampionMK3ThompsonBayes(_ThompsonBoundMixin, Leader):
    """
    Thompson Bayesian bounded leader, kept because it is best on actual MK3.
    """
    pass
