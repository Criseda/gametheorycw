"""
Robustness harness for Bayesian-family Colab leaders.

This does not try to reverse-engineer MK4/MK5/MK6. It stress-tests leaders
against plausible "slightly changed" versions of MK1/MK2/MK3:
level shifts, slope changes, noise changes, time drift, and spikes.

Run:
    uv run python tests/robustness_bayesian.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def profit(u_l: float, u_f: float) -> float:
    return (u_l - 1.0) * (100 - 5 * u_l + 3 * u_f)


class Leader:
    def __init__(self, name: str, engine):
        self.name = name
        self.engine = engine


def load_colab_classes(path: str) -> Dict[str, type]:
    namespace = {"Leader": Leader}
    exec((ROOT / path).read_text(), namespace)
    return {
        cls.__name__: cls
        for cls in Leader.__subclasses__()
        if cls.__module__ == "builtins"
    }


@dataclass(frozen=True)
class Scenario:
    family: str
    name: str
    base_level: float
    slope: float
    noise: float
    drift: float = 0.0
    spike_day: int | None = None
    spike_size: float = 0.0
    periodic_amp: float = 0.0


class PerturbedEngine:
    def __init__(self, scenario: Scenario, rng: np.random.Generator):
        self.scenario = scenario
        self.rng = rng
        self.history: Dict[int, Tuple[float, float]] = {}

    def exposed_get_price(self, date: int):
        return self.history.get(date)

    def follower_response(self, u_l: float, date: int) -> float:
        s = self.scenario
        day = date - 101
        response = s.base_level + s.slope * (u_l - 1.8)
        response += s.drift * day
        if s.periodic_amp:
            response += s.periodic_amp * np.sin(day / 3.0)
        response += self.rng.normal(0.0, s.noise)
        if s.spike_day is not None and date == s.spike_day:
            response += s.spike_size
        return max(1.0, float(response))


def scenarios() -> List[Scenario]:
    mk1_base = [
        Scenario("MK1-like", "base", 3.51, 0.05, 0.18),
        Scenario("MK1-like", "level_down", 3.25, 0.05, 0.18),
        Scenario("MK1-like", "level_up", 3.80, 0.05, 0.20),
        Scenario("MK1-like", "slope_pos", 3.50, 0.22, 0.20),
        Scenario("MK1-like", "slope_neg", 3.55, -0.12, 0.20),
        Scenario("MK1-like", "noisy", 3.51, 0.05, 0.36),
        Scenario("MK1-like", "drift_up", 3.35, 0.10, 0.18, drift=0.015),
    ]
    mk2_base = [
        Scenario("MK2-like", "base", 2.55, 0.18, 0.65),
        Scenario("MK2-like", "level_low", 2.10, 0.18, 0.70),
        Scenario("MK2-like", "level_high", 3.10, 0.18, 0.70),
        Scenario("MK2-like", "slope_low", 2.55, 0.02, 0.65),
        Scenario("MK2-like", "slope_high", 2.45, 0.42, 0.75),
        Scenario("MK2-like", "noisy", 2.55, 0.18, 1.20),
        Scenario("MK2-like", "spike", 2.55, 0.18, 0.65, spike_day=115, spike_size=45.0),
        Scenario("MK2-like", "drift_up", 2.30, 0.24, 0.65, drift=0.035),
    ]
    mk3_base = [
        Scenario("MK3-like", "base", 1.34, 0.00, 0.08),
        Scenario("MK3-like", "level_low", 1.20, 0.00, 0.08),
        Scenario("MK3-like", "level_high", 1.55, 0.00, 0.09),
        Scenario("MK3-like", "slope_pos", 1.32, 0.12, 0.09),
        Scenario("MK3-like", "slope_neg", 1.38, -0.08, 0.09),
        Scenario("MK3-like", "noisy", 1.34, 0.00, 0.18),
        Scenario("MK3-like", "drift", 1.25, 0.03, 0.08, drift=0.010),
    ]
    return mk1_base + mk2_base + mk3_base


CANDIDATES = {
    "MK1-like": [
        ("PB2MK1Tiny025", "submissions/colab_profit_bayesian_experiments_2.py"),
        ("PBExpMK1TinyProbe", "submissions/colab_profit_bayesian_experiments.py"),
        ("ProfitBayesianMK1Leader", "submissions/colab_profit_bayesian_leader.py"),
    ],
    "MK2-like": [
        ("PBExpMK2Cap26Probe3Low", "submissions/colab_profit_bayesian_experiments.py"),
        ("PB2MK2Cap26Gate30", "submissions/colab_profit_bayesian_experiments_2.py"),
        ("ProfitBayesianMK2Leader", "submissions/colab_profit_bayesian_leader.py"),
        ("AdaptiveProbeLeaderUnbound", "submissions/colab_adaptive_probe_leader.py"),
        ("ThompsonBayesianLeaderUnbound", "submissions/colab_thompson_bayesian_leader.py"),
    ],
    "MK3-like": [
        ("PBExpMK3TightSearch", "submissions/colab_profit_bayesian_experiments.py"),
        ("ProfitBayesianMK3Leader", "submissions/colab_profit_bayesian_leader.py"),
        ("ThompsonBayesianLeaderBound", "submissions/colab_thompson_bayesian_leader.py"),
        ("AdaptiveProbeLeaderBound", "submissions/colab_adaptive_probe_leader.py"),
    ],
}


def instantiate(class_name: str, path: str, engine: PerturbedEngine):
    classes = load_colab_classes(path)
    if class_name not in classes:
        raise KeyError(f"{class_name} not found in {path}")
    return classes[class_name](class_name, engine)


def run_game(class_name: str, path: str, scenario: Scenario, seed: int) -> float:
    rng = np.random.default_rng(seed)
    engine = PerturbedEngine(scenario, rng)
    leader = instantiate(class_name, path, engine)
    leader.start_simulation()

    total = 0.0
    for date in range(101, 131):
        u_l = float(leader.new_price(date))
        if scenario.family == "MK3-like":
            u_l = min(max(u_l, 1.0), 15.0)
        else:
            u_l = max(u_l, 1.0)
        u_f = engine.follower_response(u_l, date)
        engine.history[date] = (u_l, u_f)
        total += profit(u_l, u_f)

    leader.end_simulation()
    return float(total)


def summarize(values: Iterable[float]) -> Dict[str, float]:
    arr = np.array(list(values), dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "p10": float(np.percentile(arr, 10)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def run_family(family: str, seeds: int):
    family_scenarios = [s for s in scenarios() if s.family == family]
    rows = []
    for class_name, path in CANDIDATES[family]:
        all_scores = []
        scenario_means = []
        for scenario_idx, scenario in enumerate(family_scenarios):
            scores = [
                run_game(class_name, path, scenario, seed=1000 * i + 97 * scenario_idx)
                for i in range(seeds)
            ]
            all_scores.extend(scores)
            scenario_means.append((scenario.name, float(np.mean(scores))))
        stats = summarize(all_scores)
        worst_scenario = min(scenario_means, key=lambda item: item[1])
        rows.append((class_name, stats, worst_scenario))

    rows.sort(key=lambda row: (row[1]["p10"], row[1]["mean"]), reverse=True)
    return rows


def print_family(family: str, rows):
    print(f"\n{family}")
    print("-" * len(family))
    print(f"{'Leader':34s} {'mean':>10s} {'p10':>10s} {'min':>10s} {'std':>9s}  worst scenario")
    for class_name, stats, worst in rows:
        print(
            f"{class_name:34s} "
            f"{stats['mean']:10.1f} {stats['p10']:10.1f} {stats['min']:10.1f} {stats['std']:9.1f}  "
            f"{worst[0]} ({worst[1]:.1f})"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=25, help="Seeds per scenario.")
    parser.add_argument(
        "--family",
        choices=["MK1-like", "MK2-like", "MK3-like", "all"],
        default="all",
    )
    args = parser.parse_args()

    families = ["MK1-like", "MK2-like", "MK3-like"] if args.family == "all" else [args.family]
    for family in families:
        print_family(family, run_family(family, args.seeds))


if __name__ == "__main__":
    main()
