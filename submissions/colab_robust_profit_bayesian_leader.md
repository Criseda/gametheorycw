# Robust Profit Bayesian Leader

This file documents `colab_robust_profit_bayesian_leader.py`, the current best Bayesian-family Colab submission candidate.

## Class Mapping

Use one leader per follower:

| Follower | Leader Class |
| --- | --- |
| MK1 | `RobustProfitBayesianMK1` |
| MK2 | `RobustProfitBayesianMK2` |
| MK3 | `RobustProfitBayesianMK3` |

These classes are direct children of `Leader`, so they should appear in the Colab GUI dropdown.

## Current Measured Performance

Best Bayesian-only measured portfolio:

| Follower | Leader | Profit |
| --- | --- | ---: |
| MK1 | `RobustProfitBayesianMK1` | 28845.453687 |
| MK2 | `RobustProfitBayesianMK2` | 31601.666129 |
| MK3 | `RobustProfitBayesianMK3` | 16031.734943 |
| Total |  | 76478.854759 |

This improves on the original Bayesian baseline total of `76220.581707` by `258.273052`.

## How It Works

Each leader models the follower reaction as:

```text
u_F = a + b * u_L
```

The model starts from a robust historical prior. Historical outliers are filtered using a median absolute deviation rule. During the live 30-day game, accepted observations are used to refit a regularised Bayesian linear posterior.

Price selection is profit-aware. Instead of only taking the closed-form optimum, the leader scores nearby candidate prices by:

- expected profit under the current response model;
- posterior uncertainty risk;
- demand fragility when predicted demand is low;
- nearby realised live profits.

## Differences From The Original Bayesian Baseline

- **Follower-specific tuning:** MK1, MK2, and MK3 use separate probe schedules and risk settings.
- **Lower-cost probing:** MK1 uses only a tiny second-day probe because public results showed heavy probing wasted profit.
- **Robust posterior refit:** The model is refit with prior shrinkage and slope clipping after each accepted live observation.
- **Outlier rejection:** Large prediction errors are ignored after the early phase, reducing sensitivity to spike-like MK2 responses.
- **Profit-aware local search:** The final action is selected from a local grid around the model optimum using risk-adjusted profit scoring.
- **Bound safety:** MK3 is always clipped to the `[1, 15]` strategy space.

## Robustness Notes

The companion script `tests/robustness_bayesian.py` stress-tests Bayesian-family leaders against synthetic MK4/MK5/MK6-like perturbations. In those tests, the same three variants used here ranked best within their follower families.

The design is still tuned, but it is regularised: it avoids hard-coding exact follower parameters and uses live updates, robust filtering, and conservative slope bounds to reduce hidden-follower risk.
