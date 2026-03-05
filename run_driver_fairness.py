"""Run B3 driver level fairness data export across scenarios and seeds.

Outputs:
   experiment_outputs/driver_level_runs.csv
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
from run_scenarios_b1 import apply_scenario_to_simulation
from scenario_configs import SCENARIOS, ScenarioConfig


OUTPUT_DIR = "experiment_outputs"
DEFAULT_OUTPUT = os.path.join(OUTPUT_DIR, "driver_level_runs.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run driver-level fairness export")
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
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output CSV path")
    parser.add_argument(
        "--overload-hours-threshold",
        type=float,
        default=7.8,
        help="Online-hours threshold for overload flag",
    )
    parser.add_argument(
        "--overload-util-threshold",
        type=float,
        default=0.9,
        help="Utilization threshold for overload flag",
    )
    return parser.parse_args()


def scenario_list_from_arg(scenario: str) -> List[ScenarioConfig]:
    """Convert CLI scenario arg to a list of ScenarioConfig objects."""
    if scenario == "all":
        return list(SCENARIOS.values())
    return [SCENARIOS[scenario]]


def safe_div(numerator: float, denominator: float) -> float:
    """Return numerator/denominator, or 0.0 if denominator is zero."""
    return numerator / denominator if denominator else 0.0


def extract_driver_rows(
    model: simulation.SimulationModel,
    cfg: ScenarioConfig,
    seed: int,
    horizon: float,
    overload_hours_threshold: float,
    overload_util_threshold: float,
) -> List[Dict[str, float]]:
    """Extract per-driver fairness metrics from a completed simulation run."""
    state = model.state
    stats = model.stats
    now = state.current_time

    rows: List[Dict[str, float]] = []
    for driver_id, driver in state.drivers.items():
        online_start = stats.driver_online_time.get(driver_id, driver.arrival_time)
        online_end = stats.driver_offline_time.get(driver_id, now)
        online_hours = max(0.0, online_end - online_start)

        busy_hours = max(0.0, driver.total_busy_time)
        if driver.status == "busy":
            busy_hours += max(0.0, now - driver.last_state_change_time)

        busy_hours = min(busy_hours, online_hours)
        idle_hours = max(0.0, online_hours - busy_hours)
        utilization = safe_div(busy_hours, online_hours)

        net_profit = driver.revenue - driver.petrol_cost
        profit_per_hour = safe_div(net_profit, online_hours)
        overloaded_flag = int(
            online_hours > overload_hours_threshold and utilization > overload_util_threshold
        )

        rows.append(
            {
                "scenario": cfg.name,
                "description": cfg.description,
                "seed": seed,
                "horizon": horizon,
                **asdict(cfg),
                "driver_id": driver_id,
                "trips_completed": driver.trips_completed,
                "revenue": driver.revenue,
                "petrol_cost": driver.petrol_cost,
                "net_profit": net_profit,
                "online_hours": online_hours,
                "busy_hours": busy_hours,
                "idle_hours": idle_hours,
                "utilization": utilization,
                "profit_per_hour": profit_per_hour,
                "overloaded_driver": overloaded_flag,
            }
        )

    return rows


def run_one(
    cfg: ScenarioConfig,
    seed: int,
    horizon: float,
    overload_hours_threshold: float,
    overload_util_threshold: float,
) -> List[Dict[str, float]]:
    """Run one scenario-seed combination and return driver-level rows."""
    apply_scenario_to_simulation(cfg)
    model = simulation.SimulationModel(horizon=horizon, seed=seed)

    # Suppress per-event logs in simulation.py during batch execution.
    with contextlib.redirect_stdout(io.StringIO()):
        model.run()

    return extract_driver_rows(
        model=model,
        cfg=cfg,
        seed=seed,
        horizon=horizon,
        overload_hours_threshold=overload_hours_threshold,
        overload_util_threshold=overload_util_threshold,
    )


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
            rows.extend(
                run_one(
                    cfg=cfg,
                    seed=seed,
                    horizon=args.horizon,
                    overload_hours_threshold=args.overload_hours_threshold,
                    overload_util_threshold=args.overload_util_threshold,
                )
            )

    save_csv(rows, args.output)
    print(f"Saved {len(rows)} driver-level rows to: {args.output}")
    print(
        f"Scenarios: {len(scenarios)} | Seeds per scenario: {len(seeds)} | "
        f"Horizon: {args.horizon}"
    )


if __name__ == "__main__":
    main()
