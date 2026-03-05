# BoxCar Ride-Sharing Simulation

Discrete-event simulation of the BoxCar ride-sharing system in Squareshire (20 x 20 miles).

## Prerequisites

- Python 3.8+
- Required packages: `numpy`, `pandas`, `matplotlib`, `openpyxl`

Install dependencies:

```bash
pip install numpy pandas matplotlib openpyxl
```

## Data Files

Place the following datasets (provided by BoxCar) in the project root:

- `riders.xlsx` — rider request records
- `drivers.xlsx` — driver availability records

## Project Structure

| File | Description |
|------|-------------|
| `simulation.py` | Core DES engine (entities, events, matching, KPI reporting) |
| `scenario_configs.py` | Scenario parameter definitions (S0–S3) |
| `data_analysis_calibration.py` | Data analysis and parameter calibration |
| `run_scenarios_b1.py` | B1: Single-seed scenario screening |
| `run_experiments.py` | B2: Multi-seed replicated experiments (30 seeds) |
| `run_driver_fairness.py` | B3: Driver-level fairness data export |
| `analyze_experiments.py` | B2 analysis: 95% CI summary from replicated runs |
| `analyze_driver_fairness.py` | B3 analysis: Gini, P90/P10, overload metrics with CIs |
| `plot_scenario_comparison.py` | Generate scenario comparison charts |

## How to Run (Step by Step)

### Step 1: Data Calibration

Analyse the raw datasets and export calibrated parameters and diagnostic plots:

```bash
python data_analysis_calibration.py
```

Outputs are saved to `analysis_outputs/`.

### Step 2: B1 — Single-Seed Scenario Screening

Run all four scenarios (S0–S3) with a single seed to verify directional effects:

```bash
python run_scenarios_b1.py --seed 123 --horizon 50
```

Results are saved to `experiment_outputs/b1_scenario_single_run.csv`.

### Step 3: B2 — Replicated Experiments (30 seeds)

Run 30 independent replications per scenario for statistical analysis:

```bash
python run_experiments.py --start-seed 100 --num-seeds 30 --horizon 50
```

Then compute 95% confidence intervals:

```bash
python analyze_experiments.py
```

Outputs:
- `experiment_outputs/raw_runs.csv` (raw data)
- `experiment_outputs/scenario_summary.csv` (CI summary)

### Step 4: B3 — Driver Fairness Analysis

Export driver-level data across all seeds:

```bash
python run_driver_fairness.py --start-seed 100 --num-seeds 30 --horizon 50
```

Then compute fairness metrics (Gini, P90/P10, overloaded share) with CIs:

```bash
python analyze_driver_fairness.py
```

Outputs:
- `experiment_outputs/driver_level_runs.csv`
- `experiment_outputs/driver_fairness_summary.csv`
- `experiment_outputs/driver_fairness_ci_summary.csv`
- `experiment_outputs/driver_profit_distribution.png`

### Step 5: Generate Comparison Charts

```bash
python plot_scenario_comparison.py
```

Output: `experiment_outputs/scenario_comparison.png`

## Scenario Definitions

| Scenario | Description |
|----------|-------------|
| S0 | Baseline: original BoxCar assumptions |
| S1 | Calibrated: data-grounded parameters |
| S2 | Policy A: +10% driver supply (incentive programme) |
| S3 | Policy B: faster operations (speed 20 → 22 mph, tighter multiplier) |

## Quick Test

To run the simulation standalone with default (calibrated) parameters:

```bash
python simulation.py
```

This runs a single 50-hour simulation with seed 123 and prints the final KPI report.
