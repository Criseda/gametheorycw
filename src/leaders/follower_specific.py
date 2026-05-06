"""
Follower-Specific Leaders.

A multi-leader approach (cwmanual.pdf §"Implementation Options" #2): one tailored
leader per follower group. Each class fixes its own (lambda, exploration schedule,
outlier sigma, prior on b, upper bound) based on the probe-discovered profile of
the matched follower.

The shared learning machinery (Kalman/RLS update, predictive-distribution outlier
rejection, closed-form Stackelberg vertex) is the same as the Bayesian leader; what
changes is the per-follower hyper-parameter set.
"""

import numpy as np
from src.leaders.bayesian import _BayesianBase


class FSLeaderMk1(_BayesianBase):
    """
    Mk1/Mk4: medium slope (b≈0.75), moderate noise (σ≈0.20), unbounded.
    Strategy: balanced lambda, 3-day probe with wide offsets to lock onto b fast.
    """
    def __init__(self, name: str, engine):
        super().__init__(
            name=name, engine=engine,
            follower_for_prior="Mk1",
            upper_bound=float("inf"),
            lam_init=0.95, lam_min=0.90, lam_max=0.99,
            outlier_sigma=4.0,
            explore_days=3,
            explore_offsets=(0.0, 5.0, -3.0),
            adaptive_lam=True,
        )


class FSLeaderMk2(_BayesianBase):
    """
    Mk2/Mk5: high slope (b≈0.81), outlier-prone (Day-35 £51 spike), unbounded.
    Strategy: aggressive forgetting, tight 3σ outlier gate, fast lambda recovery.
    """
    def __init__(self, name: str, engine):
        super().__init__(
            name=name, engine=engine,
            follower_for_prior="Mk2",
            upper_bound=float("inf"),
            lam_init=0.92, lam_min=0.85, lam_max=0.97,
            outlier_sigma=3.0,
            explore_days=3,
            explore_offsets=(0.0, 4.0, -2.0),
            adaptive_lam=True,
        )


class FSLeaderMk3(_BayesianBase):
    """
    Mk3/Mk6: near-flat slope (b≈0.04), very low noise (σ≈0.07), capped at £15.
    Strategy: high lambda (trust prior, low noise), narrow probe, no outlier worries.
    Closed-form vertex always exceeds £15 → effectively saturates the cap.
    """
    def __init__(self, name: str, engine):
        super().__init__(
            name=name, engine=engine,
            follower_for_prior="Mk3",
            upper_bound=15.0,
            lam_init=0.98, lam_min=0.95, lam_max=0.99,
            outlier_sigma=5.0,
            explore_days=3,
            explore_offsets=(0.0, 3.0, -2.0),
            adaptive_lam=False,
        )


def follower_specific_for(follower_name: str):
    return {
        "Mk1": FSLeaderMk1,
        "Mk2": FSLeaderMk2,
        "Mk3": FSLeaderMk3,
    }[follower_name]
