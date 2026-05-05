"""
THOMPSON BAYESIAN LEADER — COLAB SCRIPT
---------------------------------------
Copy this whole file into a new code cell in the COMP34612 Colab notebook.

Select "ThompsonBayesianLeaderUnbound" for Mk1/Mk2 and likely Mk4/Mk5.
Select "ThompsonBayesianLeaderBound" for Mk3 and likely Mk6.

This extends the Bayesian leader with Thompson sampling:
  - a robust historical prior anchors the follower price at the historical
    leader price, rather than treating the historical mean as a pure intercept;
  - early high/low probes identify the reaction slope;
  - after probing, posterior samples propose prices inside a trust region
    around the posterior-mean optimum.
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


def _history_anchor(follower_name: str, prior_b: float):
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

    prior_a = y_mean - prior_b * x_mean
    return np.array([[prior_a], [prior_b]]), sigma


class _ThompsonBayesBase:
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.22
    prior_a_sd = 1.4
    prior_b_sd = 0.30
    probe_offsets = (0.0, 3.0, -2.5)
    unbound_cap = 24.0
    trust_radius = 1.2
    sample_temp = 0.45

    def __init__(self, name: str, engine):
        super().__init__(name, engine)
        self.theta_prior = np.array([[2.0], [self.prior_b]])
        self.theta = self.theta_prior.copy()
        self.posterior_cov = np.diag([self.prior_a_sd ** 2, self.prior_b_sd ** 2])
        self.sigma = 0.5
        self.observations = []
        self.n_obs = 0

    def start_simulation(self):
        self.theta_prior, self.sigma = _history_anchor(self.follower_for_prior, self.prior_b)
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

    def _upper(self):
        if np.isfinite(self.upper_bound):
            return self.upper_bound
        if self.n_obs >= 5 and self.theta[1, 0] > 0.45:
            return 28.0
        return self.unbound_cap

    def _mean_price(self):
        return optimal_price(self.theta[0, 0], self.theta[1, 0], self._upper())

    def _accept_observation(self, u_l: float, u_f: float) -> bool:
        if self.n_obs < 4:
            return True
        pred = self.theta[0, 0] + self.theta[1, 0] * u_l
        err = abs(u_f - pred)
        return err <= max(4.0 * self.sigma, 1.5)

    def _refit_posterior(self):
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
        if not np.isfinite(u_l) or not np.isfinite(u_f):
            return
        if self._accept_observation(u_l, u_f):
            self.observations.append((u_l, u_f))
            self.n_obs += 1
            self._refit_posterior()

    def _sample_theta(self, date: int):
        temp = self.sample_temp
        if date >= 112:
            temp *= 0.55
        if date >= 122:
            temp *= 0.30

        cov = self.posterior_cov * max(temp, 0.05)
        cov = cov + np.eye(2) * 1e-8
        sample = np.random.multivariate_normal(self.theta.flatten(), cov).reshape(2, 1)
        sample[1, 0] = float(np.clip(sample[1, 0], -0.8, 1.25))
        return sample

    def _thompson_price(self, date: int):
        mean_price = self._mean_price()
        upper = self._upper()

        sample = self._sample_theta(date)
        sampled_price = optimal_price(sample[0, 0], sample[1, 0], upper)

        radius = self.trust_radius
        if self.n_obs < 6:
            radius *= 1.4
        elif date >= 118:
            radius *= 0.7

        lo = clip_price(mean_price - radius, upper)
        hi = clip_price(mean_price + radius, upper)
        sampled_price = min(max(sampled_price, lo), hi)

        # If the sampled model predicts clearly worse profit than the posterior
        # mean, fall back to the mean optimum. This keeps TS exploratory but not
        # reckless in the short 30-day horizon.
        mean_profit = expected_profit(mean_price, self.theta[0, 0], self.theta[1, 0])
        sampled_profit = expected_profit(sampled_price, self.theta[0, 0], self.theta[1, 0])
        if sampled_profit < mean_profit - 6.0:
            return mean_price
        return clip_price(sampled_price, upper)

    def new_price(self, date: int) -> float:
        self._update_from_previous_day(date)

        if 101 <= date <= 103:
            base = self._mean_price()
            return clip_price(base + self.probe_offsets[date - 101], self._upper())

        return self._thompson_price(date)


class ThompsonBayesianLeaderUnbound(_ThompsonBayesBase, Leader):
    """
    Thompson-sampling Bayesian leader for unbounded followers.
    """
    follower_for_prior = "Mk1"
    upper_bound = float("inf")
    prior_b = 0.18
    prior_a_sd = 1.5
    prior_b_sd = 0.25
    probe_offsets = (0.0, 3.0, -2.5)
    unbound_cap = 24.0
    trust_radius = 1.1
    sample_temp = 0.35


class ThompsonBayesianLeaderBound(_ThompsonBayesBase, Leader):
    """
    Thompson-sampling Bayesian leader for bounded followers.
    """
    follower_for_prior = "Mk3"
    upper_bound = 15.0
    prior_b = 0.0
    prior_a_sd = 0.7
    prior_b_sd = 0.08
    probe_offsets = (0.0, 2.0, -1.5)
    trust_radius = 0.8
    sample_temp = 0.22
