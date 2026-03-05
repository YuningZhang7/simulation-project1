"""Run B1 scenario pack (S0-S3) on the current simulation model.

Usage examples:
  python run_scenarios_b1.py
  python run_scenarios_b1.py --seed 123 --horizon 50
  python run_scenarios_b1.py --scenario S1_calibrated
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import asdict
from typing import Dict, List

import simulation
from scenario_configs import SCENARIOS, ScenarioConfig


OUTPUT_DIR = "experiment_outputs"


def apply_scenario_to_simulation(cfg: ScenarioConfig) -> None:
    """Apply one scenario to simulation module globals."""
    simulation.RIDER_ARRIVAL_RATE = cfg.rider_arrival_rate
    simulation.DRIVER_ARRIVAL_RATE = cfg.driver_arrival_rate
    simulation.RIDER_PATIENCE_RATE = cfg.rider_patience_rate
    simulation.DRIVER_ONLINE_MIN = cfg.driver_online_min
    simulation.DRIVER_ONLINE_MAX = cfg.driver_online_max
    simulation.AVERAGE_SPEED = cfg.average_speed
    simulation.TRIP_TIME_MULTIPLIER_LOW = cfg.trip_time_multiplier_low
    simulation.TRIP_TIME_MULTIPLIER_HIGH = cfg.trip_time_multiplier_high
    simulation.SPATIAL_SAMPLING_MODE = cfg.spatial_sampling_mode


def compute_metrics(model: simulation.SimulationModel) -> Dict[str, float]:
    """Extract KPI metrics from a completed simulation model."""
    state = model.state
    stats = model.stats

    total_riders = len(state.riders)
    completed = len(state.completed_riders)
    abandoned = len(state.abandoned_riders)
    finalized = completed + abandoned
    unresolved = max(0, total_riders - finalized)

    # Keep service/abandonment denominator consistent with calibration:
    # only riders with final status (completed or abandoned).
    service_rate = completed / finalized if finalized else 0.0
    abandonment_rate = abandoned / finalized if finalized else 0.0
    unresolved_rate = unresolved / total_riders if total_riders else 0.0

    # Compute avg wait to pickup only for completed riders per KPI definition:
    # W_pickup = (1/C) * sum_{i in C} (t_pickup_i - t_request_i)
    pickup_waits_completed = [
        state.riders[rid].pickup_time - state.riders[rid].request_time
        for rid in state.completed_riders
        if state.riders[rid].pickup_time is not None
    ]
    avg_wait_to_pickup = (
        sum(pickup_waits_completed) / len(pickup_waits_completed)
        if pickup_waits_completed else 0.0
    )

    total_driver_time = stats.total_driver_busy_time + stats.total_driver_idle_time
    avg_driver_utilization = (
        stats.total_driver_busy_time / total_driver_time if total_driver_time else 0.0
    )

    net_profit = state.total_revenue - state.total_petrol_cost

    return {
        "total_riders": total_riders,
        "total_drivers": len(state.drivers),
        "completed_riders": completed,
        "abandoned_riders": abandoned,
        "finalized_riders": finalized,
        "unresolved_riders": unresolved,
        "service_rate": service_rate,
        "abandonment_rate": abandonment_rate,
        "unresolved_rate": unresolved_rate,
        "avg_wait_to_pickup_hours": avg_wait_to_pickup,
        "total_revenue": state.total_revenue,
        "total_petrol_cost": state.total_petrol_cost,
        "net_profit": net_profit,
        "avg_driver_utilization": avg_driver_utilization,
    }


def run_one_scenario(cfg: ScenarioConfig, seed: int, horizon: float) -> Dict[str, float]:
    """Run a single scenario with given seed and return a result row dict."""
    apply_scenario_to_simulation(cfg)

    model = simulation.SimulationModel(horizon=horizon, seed=seed)
    model.run()

    row = {
        "scenario": cfg.name,
        "description": cfg.description,
        "seed": seed,
        "horizon": horizon,
        **asdict(cfg),
    }
    row.update(compute_metrics(model))
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run B1 scenario pack")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--horizon", type=float, default=50.0, help="Simulation horizon (hours)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", *SCENARIOS.keys()],
        help="Run one scenario or all",
    )
    return parser.parse_args()


def save_csv(rows: List[Dict[str, float]], path: str) -> None:
    """Write a list of row dicts to a CSV file."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.scenario == "all":
        scenario_list = list(SCENARIOS.values())
    else:
        scenario_list = [SCENARIOS[args.scenario]]

    rows = [run_one_scenario(cfg, seed=args.seed, horizon=args.horizon) for cfg in scenario_list]

    result_path = os.path.join(OUTPUT_DIR, "b1_scenario_single_run.csv")
    save_csv(rows, result_path)

    print("\n=== B1 Scenario Pack Results (single seed) ===")
    for row in rows:
        print(
            f"{row['scenario']}: "
            f"service={row['service_rate']:.2%}, "
            f"abandon={row['abandonment_rate']:.2%}, "
            f"wait_to_pickup={row['avg_wait_to_pickup_hours']:.3f}h, "
            f"util={row['avg_driver_utilization']:.2%}, "
            f"net_profit={row['net_profit']:.2f}"
        )

    print(f"\nSaved: {result_path}")


if __name__ == "__main__":
    main()
