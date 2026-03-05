"""Create scenario comparison charts from scenario_summary.csv.

Input:
   experiment_outputs/scenario_summary.csv
Output:
   experiment_outputs/scenario_comparison.png
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_INPUT = os.path.join("experiment_outputs", "scenario_summary.csv")
DEFAULT_OUTPUT = os.path.join("experiment_outputs", "scenario_comparison.png")

METRIC_LABELS = {
    "service_rate": "Service Rate",
    "abandonment_rate": "Abandonment Rate",
    "avg_wait_to_pickup_hours": "Avg Wait to Pickup (hours)",
    "profit_per_completed_trip": "Profit per Completed Trip",
    "avg_driver_utilization": "Driver Utilization",
    "net_profit": "Net Profit",
}

METRIC_ORDER = [
    "service_rate",
    "abandonment_rate",
    "avg_wait_to_pickup_hours",
    "profit_per_completed_trip",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot scenario comparison with 95% CI error bars")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input summary CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output PNG path")
    return parser.parse_args()


def main() -> None:
    """Load scenario summary and plot 2x2 KPI comparison with 95% CI error bars."""
    args = parse_args()
    df = pd.read_csv(args.input)
    df = df[df["metric"].isin(METRIC_ORDER)].copy()

    scenarios = sorted(df["scenario"].unique().tolist())
    metrics = METRIC_ORDER

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        sub = df[df["metric"] == metric].copy()
        sub["scenario"] = pd.Categorical(sub["scenario"], categories=scenarios, ordered=True)
        sub = sub.sort_values("scenario")

        means = sub["mean"].to_numpy()
        lower = means - sub["ci95_low"].to_numpy()
        upper = sub["ci95_high"].to_numpy() - means
        yerr = [lower, upper]

        ax.errorbar(
            x=sub["scenario"],
            y=means,
            yerr=yerr,
            fmt="o",
            capsize=4,
            elinewidth=1.2,
            markersize=5,
        )
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.set_xlabel("Scenario")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Scenario Comparison (Mean with 95% CI)", fontsize=13)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
