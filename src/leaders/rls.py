import numpy as np
from src.optimisation import rls_optimal_price
from src.data_loader import load_historical_data


def _init_prior_from_history(follower_name: str):
    """
    Build a safe starting prior from historical data.

    Historical leader prices have very low variance, so the reaction slope is
    not identifiable from the first 100 days. Start with b=0 and let the
    exploration schedule estimate it during the live game.
    """
    df = load_historical_data(follower_name)
    if len(df) > 0:
        y = df["Follower's Price"].values
        median_y = np.median(y)
        mad = np.median(np.abs(y - median_y))
        y_clean = y[np.abs(y - median_y) < (5 * mad + 1e-6)]
        a_init = np.mean(y_clean)
        sigma_init = max(np.std(y_clean), 0.05)
    else:
        a_init = 2.0
        sigma_init = 1.0

    theta = np.array([[a_init], [0.0]])
    P = np.eye(2) * 10.0
    return theta, P, sigma_init


class RLSLeaderUnbound:
    """
    RLS Leader for unbounded followers (Mk1, Mk2, Mk4, Mk5).
    Warm-starts from Mk1 historical data. Price is uncapped.
    """
    def __init__(self, name: str, engine):
        self.name = name
        self.engine = engine
        self.lam = 0.90
        self.theta = np.zeros((2, 1))
        self.P = np.eye(2) * 10.0
        self.sigma = 1.0

    def start_simulation(self):
        self.theta, self.P, self.sigma = _init_prior_from_history("Mk1")

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, 'exposed_get_price'):
            return self.engine.exposed_get_price(date)
        return None

    def new_price(self, date: int) -> float:
        if date > 101:
            prev = self.get_price_from_date(date - 1)
            if prev is not None:
                u_L_prev, u_F_prev = prev
                x = np.array([[1.0], [u_L_prev]])
                error = u_F_prev - (self.theta.T @ x)[0, 0]
                in_exploration = (date <= 105)
                if in_exploration or abs(error) < max(3.0 * self.sigma, 1.0):
                    num = self.P @ x @ x.T @ self.P
                    den = self.lam + (x.T @ self.P @ x)[0, 0]
                    self.P = (1.0 / self.lam) * (self.P - num / den)
                    self.theta = self.theta + self.P @ x * error
                    self.sigma = 0.95 * self.sigma + 0.05 * abs(error)

        a, b = self.theta[0, 0], self.theta[1, 0]
        opt = rls_optimal_price(a, b, float('inf'))

        if 101 <= date <= 105:
            schedule = {101: opt, 102: opt + 3.0, 103: opt - 2.0, 104: opt + 6.0, 105: opt - 1.0}
            from src.utils import clip_price
            return clip_price(schedule[date], float('inf'))

        return opt

    def end_simulation(self):
        pass


class RLSLeaderBound:
    """
    RLS Leader for bounded followers (Mk3, Mk6).
    Warm-starts from Mk3 historical data. Price capped at £15.
    """
    def __init__(self, name: str, engine):
        self.name = name
        self.engine = engine
        self.lam = 0.90
        self.theta = np.zeros((2, 1))
        self.P = np.eye(2) * 10.0
        self.sigma = 1.0

    def start_simulation(self):
        self.theta, self.P, self.sigma = _init_prior_from_history("Mk3")

    def get_price_from_date(self, date: int):
        if hasattr(self.engine, 'exposed_get_price'):
            return self.engine.exposed_get_price(date)
        return None

    def new_price(self, date: int) -> float:
        if date > 101:
            prev = self.get_price_from_date(date - 1)
            if prev is not None:
                u_L_prev, u_F_prev = prev
                x = np.array([[1.0], [u_L_prev]])
                error = u_F_prev - (self.theta.T @ x)[0, 0]
                in_exploration = (date <= 105)
                if in_exploration or abs(error) < max(3.0 * self.sigma, 1.0):
                    num = self.P @ x @ x.T @ self.P
                    den = self.lam + (x.T @ self.P @ x)[0, 0]
                    self.P = (1.0 / self.lam) * (self.P - num / den)
                    self.theta = self.theta + self.P @ x * error
                    self.sigma = 0.95 * self.sigma + 0.05 * abs(error)

        a, b = self.theta[0, 0], self.theta[1, 0]
        opt = rls_optimal_price(a, b, 15.0)

        if 101 <= date <= 105:
            schedule = {101: opt, 102: opt + 3.0, 103: opt - 2.0, 104: opt + 6.0, 105: opt - 1.0}
            from src.utils import clip_price
            return clip_price(schedule[date], 15.0)

        return opt

    def end_simulation(self):
        pass
