# Repository Guidelines

## Project Structure & Module Organization

This is a Python 3.10 coursework project for the COMP34612 Stackelberg pricing game. Core implementation lives in `src/`: leader strategies in `src/leaders/`, shared formulas in `src/utils.py`, data loading in `src/data_loader.py`, and price optimisation in `src/optimisation.py`.

Tests and local evaluation scripts live in `tests/`. Experimental notebooks and EDA notes are in `notebooks/`. Excel workbooks are in `data/`. Colab-ready leader submissions are in `submissions/`. Treat `COMP34612_Student/` as supplied coursework material unless a task explicitly requires changing it.

## Build, Test, and Development Commands

- `uv sync`: create or update the local environment from `pyproject.toml` and `uv.lock`.
- `uv run pytest`: run the pytest suite in `tests/`.
- `uv run python tests/evaluate_rls.py`: run the mocked RLS simulation for Mk1, Mk2, and Mk3.
- `uv run jupyter lab`: start notebooks for EDA or strategy experiments.

The real obfuscated engine is Colab-oriented, so local tests should focus on model logic, optimisation, data loading, and mocked behaviour.

## Coding Style & Naming Conventions

Use standard Python style with 4-space indentation, type hints for public functions where practical, and small functions. Modules and functions use `snake_case`; classes use `PascalCase`. Leader classes should make strategy and bounds clear, for example `RLSLeaderUnbound` or `RLSLeaderBound`.

Keep comments specific to game logic or numerical choices. There is no configured formatter or linter in `pyproject.toml`; keep imports tidy and prefer NumPy/Pandas vector operations for data work.

## Testing Guidelines

Use `pytest` for unit tests. Name test files `tests/test_*.py` and test functions `test_*`. Add focused tests for formulas, bounds, optimisation outputs, and leader state updates. For stochastic simulations, assert invariants such as shape, positivity, bounds, and profit calculation rather than exact random outcomes.

## Commit & Pull Request Guidelines

Recent commits use short imperative summaries such as `add utils test` and `Add Bayesian Adaptive Leader for Colab`. Keep commits focused and describe the behavioural change.

Pull requests should include a concise summary, commands run, and any relevant simulation results. For strategy changes, mention affected followers, expected risk, and whether the Colab submission file in `submissions/` was updated.

## Agent-Specific Instructions

Do not overwrite supplied coursework files, Excel data, or Colab submission scripts unless the task explicitly calls for it. When changing leader logic in `src/leaders/`, check whether a matching `submissions/colab_*.py` file must also be updated.
