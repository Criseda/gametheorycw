# COMP34612 Stackelberg Pricing Game

This repository contains our leader strategies for the COMP34612 repeated Stackelberg pricing game. We play as the leader, choose a price `u_L` each day, observe the follower response `u_F`, and maximise 30-day accumulated profit for days 101-130.

## Game Model

Leader demand and profit are known:

```text
S_L(u_L, u_F) = 100 - 5u_L + 3u_F
Profit        = (u_L - 1) * S_L
```

Strategy bounds:

- MK1, MK2, MK4, MK5: `u_L >= 1.00`
- MK3, MK6: `1.00 <= u_L <= 15.00`

MK4, MK5, and MK6 are hidden variants of MK1, MK2, and MK3. The final approach therefore prioritises robust learning, not only public MK1/MK2/MK3 tuning.

## Final Submission File

The final Bayesian-family submission candidate is:

```text
submissions/colab_robust_profit_bayesian_leader.py
```

Paste the full file into the Colab notebook's "Your Leader" section. It defines three direct `Leader` subclasses:

| Follower | Use this class |
| --- | --- |
| MK1 | `RobustProfitBayesianMK1` |
| MK2 | `RobustProfitBayesianMK2` |
| MK3 | `RobustProfitBayesianMK3` |

The companion explanation is [submissions/colab_robust_profit_bayesian_leader.md](submissions/colab_robust_profit_bayesian_leader.md).

## Approaches Implemented

### RLS Baseline

Files:

- [src/leaders/rls.py](src/leaders/rls.py)
- [submissions/colab_rls_leader.py](submissions/colab_rls_leader.py)

The RLS leader models the follower response as `u_F = a + b u_L`, uses a safe historical prior, explores early live days, then updates with recursive least squares. This fixed an earlier unstable OLS bootstrap issue caused by low historical leader-price variance.

### Original Bayesian

File:

- [Kareem/colab_bayesian_leader.py](Kareem/colab_bayesian_leader.py)

This was the first strong Bayesian baseline. It uses an informed prior, short deterministic exploration, adaptive forgetting, and outlier rejection.

### Thompson Bayesian

File:

- [submissions/colab_thompson_bayesian_leader.py](submissions/colab_thompson_bayesian_leader.py)

This adds posterior Thompson sampling with a trust region around the posterior-mean optimum. It helped some followers but lost profit on MK1 because continued sampling was too costly over only 30 days.

### Adaptive Probe

File:

- [submissions/colab_adaptive_probe_leader.py](submissions/colab_adaptive_probe_leader.py)

This strategy uses short high/low probing and a regularised Bayesian/ridge refit. It performed well on MK2, but the later robust Bayesian portfolio is the preferred Bayesian-family final.

### Rolling CV OLS

File:

- [submissions/colab_rolling_cv_ols_leader.py](submissions/colab_rolling_cv_ols_leader.py)

This is a live rolling OLS experiment with cross-validated window selection. It achieved the best public MK1 result among our methods, but was weak on MK2 in our implementation and is not the final Bayesian submission.

### Robust Profit Bayesian

Files:

- [submissions/colab_robust_profit_bayesian_leader.py](submissions/colab_robust_profit_bayesian_leader.py)
- [submissions/colab_robust_profit_bayesian_leader.md](submissions/colab_robust_profit_bayesian_leader.md)

This is the current final Bayesian-family approach. It keeps a regularised Bayesian response model, filters historical outliers, rejects large live prediction errors, clips slopes, and selects prices using a risk-adjusted local profit search. It packages the best Bayesian-only variants for MK1, MK2, and MK3.

## Results Tracking

Actual Colab results are recorded in:

```text
COLAB_RESULTS.md
```

Best measured Bayesian-only portfolio:

| Follower | Class | Profit |
| --- | --- | ---: |
| MK1 | `RobustProfitBayesianMK1` | 28845.453687 |
| MK2 | `RobustProfitBayesianMK2` | 31601.666129 |
| MK3 | `RobustProfitBayesianMK3` | 16031.734943 |
| Total |  | 76478.854759 |

## Project Structure

```text
src/                 Local Python modules and reusable strategy code
src/leaders/         Local leader implementations
tests/               Unit tests, evaluation scripts, robustness harness
submissions/         Monolithic Colab-ready leader files
visuals/             Presentation figure generator and generated images
data/                Colab-generated or historical experiment outputs
notebooks/           EDA and development notebooks
COMP34612_Student/   Provided game platform files
```

Treat `COMP34612_Student/` as supplied platform material.

## Development Commands

Set up the environment:

```bash
uv sync
```

Run unit tests:

```bash
uv run pytest
```

Run the local RLS mock evaluation:

```bash
uv run python tests/evaluate_rls.py
```

Run Bayesian-family robustness stress tests:

```bash
uv run python tests/robustness_bayesian.py
```

Generate presentation visuals:

```bash
uv run python visuals/make_figures.py
```

## Presentation Visuals

Presentation figures live in:

```text
visuals/generated/
```

The generator [visuals/make_figures.py](visuals/make_figures.py) creates PNG and SVG versions of:

- total profit comparison across our methods;
- per-follower profit comparison;
- robust Bayesian improvement waterfall;
- iteration progress;
- robustness lower-tail summary;
- robust profit Bayesian algorithm flow.

## Colab Usage

1. Open the provided `comp34612_project.ipynb` in Google Colab.
2. Upload `comp34612.zip` when prompted by the notebook.
3. Run the setup/import cells.
4. Paste the full contents of `submissions/colab_robust_profit_bayesian_leader.py` into a new code cell.
5. Run the cell.
6. Select the matching leader class for MK1, MK2, or MK3 in the GUI.

No external dependencies beyond the Colab/project environment are required.
