"""Analyze driver fairness and create distribution chart.

Inputs:
   experiment_outputs/driver_level_runs.csv
Outputs:
   experiment_outputs/driver_fairness_summary.csv
   experiment_outputs/driver_profit_distribution.png
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT = os.path.join("experiment_outputs", "driver_level_runs.csv")
DEFAULT_SUMMARY_OUTPUT = os.path.join("experiment_outputs", "driver_fairness_summary.csv")
DEFAULT_BY_SEED_OUTPUT = os.path.join("experiment_outputs", "driver_fairness_by_seed.csv")
DEFAULT_CI_OUTPUT = os.path.join("experiment_outputs", "driver_fairness_ci_summary.csv")
DEFAULT_PLOT_OUTPUT = os.path.join("experiment_outputs", "driver_profit_distribution.png")

FAIRNESS_METRICS = [
    "mean_profit_per_hour",
    "median_profit_per_hour",
    "p10_profit_per_hour",
    "p90_profit_per_hour",
    "p90_p10_ratio",
    "gini_profit_per_hour",
    "mean_online_hours",
    "mean_utilization",
    "overloaded_share",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze driver-level fairness metrics")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input driver-level CSV")
    parser.add_argument(
        "--by-seed-output",
        type=str,
        default=DEFAULT_BY_SEED_OUTPUT,
        help="Output per-scenario-per-seed fairness CSV",
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default=DEFAULT_SUMMARY_OUTPUT,
        help="Output scenario-level fairness summary CSV (seed-averaged)",
    )
    parser.add_argument(
        "--ci-output",
        type=str,
        default=DEFAULT_CI_OUTPUT,
        help="Output long-format fairness CI summary CSV",
    )
    parser.add_argument(
        "--plot-output",
        type=str,
        default=DEFAULT_PLOT_OUTPUT,
        help="Output driver profit distribution PNG",
    )
    return parser.parse_args()


def gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient for an array of values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    min_x = np.min(x)
    if min_x < 0:
        x = x - min_x
    if np.allclose(x.sum(), 0.0):
        return 0.0
    x_sorted = np.sort(x)
    n = x_sorted.size
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * x_sorted)) / (n * np.sum(x_sorted)) - (n + 1) / n)


def summarize_group(group: pd.DataFrame) -> Dict[str, float]:
    """Compute fairness metrics (Gini, P10/P90, overload) for one scenario-seed group."""
    pph = group["profit_per_hour"].to_numpy(dtype=float)
    online = group["online_hours"].to_numpy(dtype=float)
    util = group["utilization"].to_numpy(dtype=float)
    overloaded = group["overloaded_driver"].to_numpy(dtype=float)

    p10 = float(np.percentile(pph, 10)) if len(pph) else 0.0
    p90 = float(np.percentile(pph, 90)) if len(pph) else 0.0

    return {
        "n_driver_records": int(len(group)),
        "mean_profit_per_hour": float(np.mean(pph)) if len(pph) else 0.0,
        "median_profit_per_hour": float(np.median(pph)) if len(pph) else 0.0,
        "p10_profit_per_hour": p10,
        "p90_profit_per_hour": p90,
        "p90_p10_ratio": float(p90 / p10) if p10 > 0 else np.nan,
        "gini_profit_per_hour": gini(pph),
        "mean_online_hours": float(np.mean(online)) if len(online) else 0.0,
        "mean_utilization": float(np.mean(util)) if len(util) else 0.0,
        "overloaded_share": float(np.mean(overloaded)) if len(overloaded) else 0.0,
    }


def _t_critical_975(df: int) -> float:
    """Return t_{0.025, df} for a two-tailed 95% CI (no scipy dependency)."""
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
    closest = min(_TABLE, key=lambda k: abs(k - df))
    return _TABLE[closest]


def summarize_series(values: np.ndarray) -> Dict[str, float]:
    """Compute mean, std, and 95% t-based CI for a series of seed-level values."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}

    m = float(np.mean(vals))
    if n == 1:
        std = 0.0
        half = 0.0
    else:
        std = float(np.std(vals, ddof=1))
        t_crit = _t_critical_975(n - 1)
        half = t_crit * std / math.sqrt(n)

    return {
        "n": n,
        "mean": m,
        "std": std,
        "ci95_low": m - half,
        "ci95_high": m + half,
    }


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)

    required_columns = {"scenario", "seed", "profit_per_hour", "online_hours", "utilization", "overloaded_driver"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in input: {sorted(missing)}")

    # Fairness metrics per (scenario, seed) run.
    by_seed_rows = []
    for (scenario, seed), group in df.groupby(["scenario", "seed"], sort=True):
        row = {"scenario": scenario, "seed": int(seed)}
        row.update(summarize_group(group))
        by_seed_rows.append(row)
    by_seed = pd.DataFrame(by_seed_rows)

    # Scenario-level summary based on seed-level metrics (equal weight per seed).
    scenario_rows = []
    ci_rows = []
    for scenario, group in by_seed.groupby("scenario", sort=True):
        scenario_row = {
            "scenario": scenario,
            "n_seeds": int(group["seed"].nunique()),
            "n_driver_records": int((df["scenario"] == scenario).sum()),
        }
        for metric in FAIRNESS_METRICS:
            stats = summarize_series(group[metric].to_numpy(dtype=float))
            scenario_row[metric] = stats["mean"]
            scenario_row[f"{metric}_std"] = stats["std"]
            scenario_row[f"{metric}_ci95_low"] = stats["ci95_low"]
            scenario_row[f"{metric}_ci95_high"] = stats["ci95_high"]
            ci_rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "n": stats["n"],
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "ci95_low": stats["ci95_low"],
                    "ci95_high": stats["ci95_high"],
                }
            )
        scenario_rows.append(scenario_row)

    summary = pd.DataFrame(scenario_rows)
    ci_summary = pd.DataFrame(ci_rows)

    os.makedirs(os.path.dirname(args.by_seed_output) or ".", exist_ok=True)
    by_seed.to_csv(args.by_seed_output, index=False)

    os.makedirs(os.path.dirname(args.summary_output) or ".", exist_ok=True)
    summary.to_csv(args.summary_output, index=False)

    os.makedirs(os.path.dirname(args.ci_output) or ".", exist_ok=True)
    ci_summary.to_csv(args.ci_output, index=False)

    scenarios = sorted(df["scenario"].unique().tolist())
    plot_data = [df.loc[df["scenario"] == s, "profit_per_hour"].to_numpy(dtype=float) for s in scenarios]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    bp = ax.boxplot(plot_data, tick_labels=scenarios, patch_artist=True, showfliers=False)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"]
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.65)

    ax.set_title("Driver Profit per Hour Distribution by Scenario")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Profit per Hour")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15)

    os.makedirs(os.path.dirname(args.plot_output) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.plot_output, bbox_inches="tight")

    print(f"Read driver-level rows: {len(df)} from {args.input}")
    print(f"Saved fairness by-seed summary: {args.by_seed_output}")
    print(f"Saved fairness summary: {args.summary_output}")
    print(f"Saved fairness CI summary: {args.ci_output}")
    print(f"Saved fairness plot: {args.plot_output}")


if __name__ == "__main__":
    main()
