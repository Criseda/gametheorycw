# Presentation Visuals

This section contains reproducible figures for the coursework presentation.

## Generate Figures

Run from the repository root:

```bash
uv run python visuals/make_figures.py
```

Figures are written to:

```text
visuals/generated/
```

Each figure is saved as both `.png` and `.svg`.

## Figure List

- `01_total_profit_ranking`: total profit comparison across our main methods.
- `02_per_follower_profit`: MK1/MK2/MK3 grouped comparison for our main methods.
- `03_bayesian_improvement_waterfall`: how the final robust Bayesian portfolio improves on the original Bayesian baseline.
- `04_iteration_progress`: progression of measured robust Bayesian totals as we iterated.
- `05_robustness_p10`: synthetic hidden-follower robustness summary.
- `06_algorithm_flow`: visual explanation of the robust profit Bayesian pipeline.

## Notes

The data is embedded in `make_figures.py` from our actual Colab measurements recorded in `COLAB_RESULTS.md`. The figures intentionally do not compare against other groups or include externally sourced scores. The robustness figure uses the deterministic local stress-test output from `tests/robustness_bayesian.py --seeds 8`.
