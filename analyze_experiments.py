"""Summarize replicated experiment results with 95% confidence intervals.

Inputs:
   experiment_outputs/raw_runs.csv
Outputs:
   experiment_outputs/scenario_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from statistics import mean, stdev
from typing import Dict, List


DEFAULT_INPUT = os.path.join("experiment_outputs", "raw_runs.csv")
DEFAULT_OUTPUT = os.path.join("experiment_outputs", "scenario_summary.csv")

METRICS = [
    "service_rate",
    "abandonment_rate",
    "avg_wait_to_pickup_hours",
    "profit_per_completed_trip",
    "avg_driver_utilization",
    "net_profit",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze multi-seed scenario experiment outputs")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input raw runs CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output summary CSV")
    return parser.parse_args()


def read_rows(path: str) -> List[Dict[str, str]]:
    """Read all rows from a CSV file into a list of dicts."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _t_critical_975(df: int) -> float:
    """Return t_{0.025, df} for a two-tailed 95% CI (no scipy dependency)."""
    # Lookup table for common degrees of freedom
    _TABLE = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 14: 2.145, 15: 2.131, 19: 2.093,
        20: 2.086, 24: 2.064, 25: 2.060, 29: 2.045, 30: 2.042,
        39: 2.023, 40: 2.021, 49: 2.010, 59: 2.001, 99: 1.984,
        119: 1.980,
    }
    if df in _TABLE:
        return _TABLE[df]
    # For large df, use z approximation (converges to 1.96)
    if df > 120:
        return 1.96
    # Linear interpolation between nearest known values
    keys = sorted(_TABLE.keys())
    for i in range(len(keys) - 1):
        if keys[i] < df < keys[i + 1]:
            lo, hi = keys[i], keys[i + 1]
            frac = (df - lo) / (hi - lo)
            return _TABLE[lo] + frac * (_TABLE[hi] - _TABLE[lo])
    return 1.96


def summarize_metric(values: List[float]) -> Dict[str, float]:
    """Compute mean, std, and 95% t-based CI for a list of replicated values."""
    n = len(values)
    m = mean(values) if n else 0.0
    if n <= 1:
        std = 0.0
        ci_half_width = 0.0
    else:
        std = stdev(values)
        # t_{0.025, n-1} critical value for 95% CI
        # For n=30: t_{0.025,29} ≈ 2.04523
        t_crit = _t_critical_975(n - 1)
        ci_half_width = t_crit * std / math.sqrt(n)

    return {
        "n": n,
        "mean": m,
        "std": std,
        "ci95_low": m - ci_half_width,
        "ci95_high": m + ci_half_width,
    }


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)

    by_scenario: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scenario = row["scenario"]
        for metric in METRICS:
            by_scenario[scenario][metric].append(float(row[metric]))

    summary_rows: List[Dict[str, float]] = []
    for scenario, metrics in sorted(by_scenario.items()):
        for metric in METRICS:
            stats = summarize_metric(metrics[metric])
            summary_rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    **stats,
                }
            )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scenario", "metric", "n", "mean", "std", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Read {len(rows)} raw rows from: {args.input}")
    print(f"Saved summary rows ({len(summary_rows)}) to: {args.output}")


if __name__ == "__main__":
    main()
