import numpy as np
from src.optimisation import rls_optimal_price
from src.data_loader import load_historical_data
from src.utils import clip_price


def _build_prior(follower_name: str, b_prior: float = 0.4):
    """
    Informed Bayesian prior. Historical u_L has near-zero variance
    so b cannot be estimated; we set b = 0.4 (probe-known mid-range).
    """
    df = load_historical_data(follower_name)
    if len(df) > 0:
        y = df["Follower's Price"].values
        median_y = np.median(y)
        mad = np.median(np.abs(y - median_y))
        y_clean = y[np.abs(y - median_y) < (5 * mad + 1e-6)]
        a_init = float(np.mean(y_clean))
        sigma_init = max(float(np.std(y_clean)), 0.05)
    else:
        a_init = 2.0
        sigma_init = 1.0

    theta = np.array([[a_init], [b_prior]])
    P = np.array([[1.0, 0.0],
                  [0.0, 2.0]])
    return theta, P, sigma_init


class _BayesianBase:
    """
    Bayesian Adaptive Leader with informed prior, adaptive forgetting,
    and predictive-distribution outlier rejection.
    """
    def __init__(self, name: str, engine, follower_for_prior: str,
                 upper_bound: float, lam_init: float = 0.97,
                 lam_min: float = 0.88, lam_max: float = 0.99,
                 outlier_sigma: float = 4.0, explore_days: int = 3,
                 explore_offsets=(0.0, 4.0, -3.0),
                 adaptive_lam: bool = True):
        self.name = name
        self.engine = engine
        self.follower_for_prior = follower_for_prior
        self.upper_bound = upper_bound
        self.lam_init = lam_init
        self.lam = lam_init
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.outlier_sigma = outlier_sigma
        self.explore_days = explore_days
        self.explore_offsets = explore_offsets
        self.adaptive_lam = adaptive_lam
        self.theta = np.zeros((2, 1))
        self.P = np.eye(2) * 10.0
        self.sigma = 1.0
        self.n_obs = 0
        self.recent_errors = []

    def start_simulation(self):
        self.theta, self.P, self.sigma = _build_prior(self.follower_for_prior)
        self.lam = self.lam_init
        self.n_obs = 0
        self.recent_errors = []

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, "exposed_get_price"):
            return self.engine.exposed_get_price(date)
        return None

    def _update(self, u_L, u_F):
        x = np.array([[1.0], [u_L]])
        pred = (self.theta.T @ x)[0, 0]
        error = u_F - pred

        pred_var = self.sigma ** 2 * (1.0 + (x.T @ self.P @ x)[0, 0])
        pred_std = max(np.sqrt(pred_var), 0.1)

        if self.n_obs > 3 and abs(error) > self.outlier_sigma * pred_std:
            return

        num = self.P @ x @ x.T @ self.P
        den = self.lam + (x.T @ self.P @ x)[0, 0]
        self.P = (1.0 / self.lam) * (self.P - num / den)
        self.theta = self.theta + self.P @ x * error

        self.sigma = 0.9 * self.sigma + 0.1 * abs(error)
        self.sigma = max(self.sigma, 0.05)

        self.recent_errors.append(abs(error))
        if len(self.recent_errors) > 10:
            self.recent_errors.pop(0)
        self.n_obs += 1

        if self.adaptive_lam and len(self.recent_errors) >= 3:
            recent_mean = float(np.mean(self.recent_errors[-5:]))
            if recent_mean > 2.0 * self.sigma:
                self.lam = max(self.lam - 0.02, self.lam_min)
            elif recent_mean < 0.5 * self.sigma:
                self.lam = min(self.lam + 0.01, self.lam_max)

    def new_price(self, date: int) -> float:
        if date > 101:
            prev = self.get_price_from_date(date - 1)
            if prev is not None:
                self._update(prev[0], prev[1])

        a, b = self.theta[0, 0], self.theta[1, 0]
        opt = rls_optimal_price(a, b, self.upper_bound)

        explore_end = 100 + self.explore_days
        if 101 <= date <= explore_end:
            offset = self.explore_offsets[date - 101]
            return clip_price(opt + offset, self.upper_bound)

        return opt

    def end_simulation(self):
        pass


class BayesianLeaderUnbound(_BayesianBase):
    def __init__(self, name: str, engine, **kwargs):
        super().__init__(name, engine, follower_for_prior="Mk1",
                         upper_bound=float("inf"), **kwargs)


class BayesianLeaderBound(_BayesianBase):
    def __init__(self, name: str, engine, **kwargs):
        super().__init__(name, engine, follower_for_prior="Mk3",
                         upper_bound=15.0,
                         explore_offsets=(0.0, 3.0, -2.0), **kwargs)
