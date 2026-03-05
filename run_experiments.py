"""Run replicated experiments for B2 (multi-seed scenario evaluation).

Outputs:
   experiment_outputs/raw_runs.csv
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
from dataclasses import asdict
from typing import Dict, List

import simulation
from run_scenarios_b1 import apply_scenario_to_simulation, compute_metrics
from scenario_configs import SCENARIOS, ScenarioConfig


OUTPUT_DIR = "experiment_outputs"
DEFAULT_OUTPUT = os.path.join(OUTPUT_DIR, "raw_runs.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run replicated multi-seed scenario experiments")
    parser.add_argument("--horizon", type=float, default=50.0, help="Simulation horizon (hours)")
    parser.add_argument("--start-seed", type=int, default=100, help="Starting seed (inclusive)")
    parser.add_argument("--num-seeds", type=int, default=30, help="Number of seeds per scenario")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", *SCENARIOS.keys()],
        help="Run one scenario or all",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="CSV output path")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full per-event simulation logs for each run",
    )
    return parser.parse_args()


def scenario_list_from_arg(scenario: str) -> List[ScenarioConfig]:
    """Convert CLI --scenario arg to a list of ScenarioConfig objects."""
    if scenario == "all":
        return list(SCENARIOS.values())
    return [SCENARIOS[scenario]]


def run_one(cfg: ScenarioConfig, seed: int, horizon: float, verbose: bool = False) -> Dict[str, float]:
    """Run one scenario-seed combination and return a result row dict."""
    apply_scenario_to_simulation(cfg)
    model = simulation.SimulationModel(horizon=horizon, seed=seed)
    if verbose:
        model.run()
    else:
        # Batch mode should keep output compact.
        with contextlib.redirect_stdout(io.StringIO()):
            model.run()

    row: Dict[str, float] = {
        "scenario": cfg.name,
        "description": cfg.description,
        "seed": seed,
        "horizon": horizon,
        **asdict(cfg),
    }
    row.update(compute_metrics(model))
    row["profit_per_completed_trip"] = (
        row["net_profit"] / row["completed_riders"] if row["completed_riders"] else 0.0
    )
    return row


def save_csv(rows: List[Dict[str, float]], path: str) -> None:
    """Write a list of row dicts to a CSV file."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    seeds = list(range(args.start_seed, args.start_seed + args.num_seeds))
    scenarios = scenario_list_from_arg(args.scenario)

    rows: List[Dict[str, float]] = []
    for cfg in scenarios:
        for seed in seeds:
            rows.append(run_one(cfg, seed=seed, horizon=args.horizon, verbose=args.verbose))

    save_csv(rows, args.output)
    print(f"Saved {len(rows)} rows to: {args.output}")
    print(
        f"Scenarios: {len(scenarios)} | Seeds per scenario: {len(seeds)} | "
        f"Horizon: {args.horizon}"
    )


if __name__ == "__main__":
    main()
