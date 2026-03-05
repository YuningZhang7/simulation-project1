"""Data analysis and calibration script for BoxCar rider/driver datasets.

Reads riders.xlsx and drivers.xlsx, derives calibration parameters
(arrival rates, online duration, trip-time ratio, spatial distributions),
and exports summary CSVs and diagnostic plots to analysis_outputs/.
"""

import os
import re
import math

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit(
        f"Missing dependency: {e.name}. "
        "Install requirements with: pip install -r requirements.txt"
    ) from e


#File paths and output directory

RIDERS_FILE = "riders.xlsx"
DRIVERS_FILE = "drivers.xlsx"
OUTPUT_DIR = "analysis_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


#Read data

riders = pd.read_excel(RIDERS_FILE)
drivers = pd.read_excel(DRIVERS_FILE)

print("Riders shape:", riders.shape)
print("Drivers shape:", drivers.shape)

print("\nRiders columns:")
print(riders.columns.tolist())

print("\nDrivers columns:")
print(drivers.columns.tolist())

print("\nRiders status counts:")
print(riders["status"].value_counts(dropna=False))

print("\nDrivers status counts:")
print(drivers["status"].value_counts(dropna=False))



#Helper functions


def parse_location(loc):
    """
    Parse a location string into (x, y) coordinates.
    Compatible formats: "(1.2, 3.4)", "[1.2, 3.4]", "1.2, 3.4", "POINT (1.2 3.4)"
    """
    if pd.isna(loc):
        return (np.nan, np.nan)

    s = str(loc).strip()
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if len(nums) >= 2:
        return (float(nums[0]), float(nums[1]))
    return (np.nan, np.nan)


def interarrival_stats(time_series):
    """
    Compute inter-arrival statistics from a sorted time series (in hours).
    """
    t = pd.Series(time_series).dropna().sort_values().reset_index(drop=True)
    inter = t.diff().dropna()

    if len(inter) == 0:
        return {
            "n_interarrivals": 0,
            "mean_hours": np.nan,
            "mean_minutes": np.nan,
            "rate_per_hour": np.nan,
            "std_hours": np.nan,
            "cv": np.nan
        }

    mean_h = inter.mean()
    std_h = inter.std(ddof=1)
    cv = std_h / mean_h if mean_h > 0 else np.nan
    rate = 1.0 / mean_h if mean_h > 0 else np.nan

    return {
        "n_interarrivals": len(inter),
        "mean_hours": mean_h,
        "mean_minutes": mean_h * 60,
        "rate_per_hour": rate,
        "std_hours": std_h,
        "cv": cv
    }


def euclidean_distance(x1, y1, x2, y2):
    """Compute Euclidean distance between two points (vectorised for pandas)."""
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def add_grid_columns(df, x_col, y_col, prefix, bins=(0, 5, 10, 15, 20), right=True):
    """
    Add grid bin columns to coordinates for heatmap / zone analysis.
    """
    df[f"{prefix}_x_bin"] = pd.cut(df[x_col], bins=bins, include_lowest=True, right=right)
    df[f"{prefix}_y_bin"] = pd.cut(df[y_col], bins=bins, include_lowest=True, right=right)
    return df




#Convert time columns to datetime

rider_time_cols = ["request_datetime", "pickup_datetime", "dropoff_datetime"]
driver_time_cols = ["arrival_datetime", "offline_datetime"]

for col in rider_time_cols:
    if col in riders.columns:
        riders[col] = pd.to_datetime(riders[col], errors="coerce")

for col in driver_time_cols:
    if col in drivers.columns:
        drivers[col] = pd.to_datetime(drivers[col], errors="coerce")


# 5. Parse rider coordinates

riders[["pickup_x", "pickup_y"]] = riders["pickup_location"].apply(
    lambda s: pd.Series(parse_location(s))
)
riders[["dropoff_x", "dropoff_y"]] = riders["dropoff_location"].apply(
    lambda s: pd.Series(parse_location(s))
)


#Parse driver coordinates

drivers[["init_x", "init_y"]] = drivers["initial_location"].apply(
    lambda s: pd.Series(parse_location(s))
)
drivers[["current_x", "current_y"]] = drivers["current_location"].apply(
    lambda s: pd.Series(parse_location(s))
)


#Rider derived variables

riders["request_to_pickup_min"] = (
    (riders["pickup_datetime"] - riders["request_datetime"]).dt.total_seconds() / 60
)

riders["in_vehicle_time_min"] = (
    (riders["dropoff_datetime"] - riders["pickup_datetime"]).dt.total_seconds() / 60
)

riders["trip_distance"] = euclidean_distance(
    riders["pickup_x"], riders["pickup_y"],
    riders["dropoff_x"], riders["dropoff_y"]
)

# baseline expected trip time using 20 mph
riders["expected_trip_time_min"] = riders["trip_distance"] / 20.0 * 60.0

riders["trip_time_ratio"] = riders["in_vehicle_time_min"] / riders["expected_trip_time_min"]


#Driver derived variables

drivers["online_duration_hr"] = (
    (drivers["offline_datetime"] - drivers["arrival_datetime"]).dt.total_seconds() / 3600
)


#Final status and unfinished requests

final_riders = riders[riders["status"].isin(["dropped-off", "abandoned"])].copy()
completed_riders = riders[riders["status"] == "dropped-off"].copy()
unfinished_riders = riders[riders["status"].isin(["pickup-scheduled", "dropoff-scheduled"])].copy()

print("Final riders:", final_riders.shape)
print("Completed riders:", completed_riders.shape)
print("Unfinished riders:", unfinished_riders.shape)


#Add grid bin columns

riders = add_grid_columns(riders, "pickup_x", "pickup_y", "pickup")
riders = add_grid_columns(riders, "dropoff_x", "dropoff_y", "dropoff")
drivers = add_grid_columns(drivers, "init_x", "init_y", "init")
drivers = add_grid_columns(drivers, "current_x", "current_y", "current")



#Arrival process calibration

rider_arrival_stats = interarrival_stats(riders["request_time"])
driver_arrival_stats = interarrival_stats(drivers["arrival_time"])

arrival_summary = pd.DataFrame([
    {
        "component": "Rider arrivals",
        "mean_interarrival_hours": rider_arrival_stats["mean_hours"],
        "mean_interarrival_minutes": rider_arrival_stats["mean_minutes"],
        "estimated_rate_per_hour": rider_arrival_stats["rate_per_hour"],
        "cv": rider_arrival_stats["cv"]
    },
    {
        "component": "Driver arrivals",
        "mean_interarrival_hours": driver_arrival_stats["mean_hours"],
        "mean_interarrival_minutes": driver_arrival_stats["mean_minutes"],
        "estimated_rate_per_hour": driver_arrival_stats["rate_per_hour"],
        "cv": driver_arrival_stats["cv"]
    }
])

print("\n=== Arrival Summary ===")
print(arrival_summary)

arrival_summary.to_csv(os.path.join(OUTPUT_DIR, "arrival_summary.csv"), index=False)


#Driver online duration calibration

duration_summary = drivers["online_duration_hr"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_frame(name="online_duration_hr")
print("\n=== Driver Online Duration Summary ===")
print(duration_summary)

duration_summary.to_csv(os.path.join(OUTPUT_DIR, "driver_online_duration_summary.csv"))


#Spatial distribution summaries

spatial_summary = pd.DataFrame([
    {
        "group": "Rider pickup",
        "mean_x": riders["pickup_x"].mean(),
        "mean_y": riders["pickup_y"].mean(),
        "std_x": riders["pickup_x"].std(),
        "std_y": riders["pickup_y"].std()
    },
    {
        "group": "Rider dropoff",
        "mean_x": riders["dropoff_x"].mean(),
        "mean_y": riders["dropoff_y"].mean(),
        "std_x": riders["dropoff_x"].std(),
        "std_y": riders["dropoff_y"].std()
    },
    {
        "group": "Driver initial",
        "mean_x": drivers["init_x"].mean(),
        "mean_y": drivers["init_y"].mean(),
        "std_x": drivers["init_x"].std(),
        "std_y": drivers["init_y"].std()
    },
    {
        "group": "Driver current",
        "mean_x": drivers["current_x"].mean(),
        "mean_y": drivers["current_y"].mean(),
        "std_x": drivers["current_x"].std(),
        "std_y": drivers["current_y"].std()
    }
])

print("\n=== Spatial Summary ===")
print(spatial_summary)

spatial_summary.to_csv(os.path.join(OUTPUT_DIR, "spatial_summary.csv"), index=False)


#Trip-time calibration

trip_ratio_valid = completed_riders[
    completed_riders["trip_time_ratio"].notna() &
    np.isfinite(completed_riders["trip_time_ratio"]) &
    (completed_riders["trip_time_ratio"] > 0)
].copy()

trip_summary = pd.DataFrame([
    {
        "metric": "trip_distance_miles_mean",
        "value": completed_riders["trip_distance"].mean()
    },
    {
        "metric": "trip_distance_miles_median",
        "value": completed_riders["trip_distance"].median()
    },
    {
        "metric": "in_vehicle_time_min_mean",
        "value": completed_riders["in_vehicle_time_min"].mean()
    },
    {
        "metric": "in_vehicle_time_min_median",
        "value": completed_riders["in_vehicle_time_min"].median()
    },
    {
        "metric": "trip_time_ratio_mean",
        "value": trip_ratio_valid["trip_time_ratio"].mean()
    },
    {
        "metric": "trip_time_ratio_p05",
        "value": trip_ratio_valid["trip_time_ratio"].quantile(0.05)
    },
    {
        "metric": "trip_time_ratio_p95",
        "value": trip_ratio_valid["trip_time_ratio"].quantile(0.95)
    },
    {
        "metric": "trip_time_ratio_min",
        "value": trip_ratio_valid["trip_time_ratio"].min()
    },
    {
        "metric": "trip_time_ratio_max",
        "value": trip_ratio_valid["trip_time_ratio"].max()
    }
])

print("\n=== Trip-Time Summary ===")
print(trip_summary)

trip_summary.to_csv(os.path.join(OUTPUT_DIR, "trip_time_summary.csv"), index=False)



#Rider service-level metrics

num_dropped = (final_riders["status"] == "dropped-off").sum()
num_abandoned = (final_riders["status"] == "abandoned").sum()
num_final = len(final_riders)

abandonment_rate = num_abandoned / num_final if num_final > 0 else np.nan

pickup_wait_valid = riders["request_to_pickup_min"].dropna()

service_summary = pd.DataFrame([
    {"metric": "final_riders_count", "value": num_final},
    {"metric": "dropped_off_count", "value": num_dropped},
    {"metric": "abandoned_count", "value": num_abandoned},
    {"metric": "abandonment_rate", "value": abandonment_rate},
    {"metric": "pickup_wait_mean_min", "value": pickup_wait_valid.mean()},
    {"metric": "pickup_wait_median_min", "value": pickup_wait_valid.median()},
    {"metric": "pickup_wait_p95_min", "value": pickup_wait_valid.quantile(0.95)},
    {"metric": "pickup_wait_max_min", "value": pickup_wait_valid.max()}
])

print("\n=== Service Summary ===")
print(service_summary)

service_summary.to_csv(os.path.join(OUTPUT_DIR, "service_summary.csv"), index=False)


#Spatial wait time by pickup grid zone

pickup_wait_by_zone = (
    riders.dropna(subset=["request_to_pickup_min", "pickup_x_bin", "pickup_y_bin"])
    .groupby(["pickup_y_bin", "pickup_x_bin"], observed=False)["request_to_pickup_min"]
    .agg(["count", "mean", "median"])
    .reset_index()
    .sort_values(["pickup_y_bin", "pickup_x_bin"])
)

print("\n=== Pickup Wait by Zone ===")
print(pickup_wait_by_zone.head(20))

pickup_wait_by_zone.to_csv(os.path.join(OUTPUT_DIR, "pickup_wait_by_zone.csv"), index=False)


#4x4 grid frequency tables

pickup_grid_counts = pd.crosstab(riders["pickup_y_bin"], riders["pickup_x_bin"])
dropoff_grid_counts = pd.crosstab(riders["dropoff_y_bin"], riders["dropoff_x_bin"])
driver_init_grid_counts = pd.crosstab(drivers["init_y_bin"], drivers["init_x_bin"])
driver_current_grid_counts = pd.crosstab(drivers["current_y_bin"], drivers["current_x_bin"])

pickup_grid_counts.to_csv(os.path.join(OUTPUT_DIR, "pickup_grid_counts.csv"))
dropoff_grid_counts.to_csv(os.path.join(OUTPUT_DIR, "dropoff_grid_counts.csv"))
driver_init_grid_counts.to_csv(os.path.join(OUTPUT_DIR, "driver_init_grid_counts.csv"))
driver_current_grid_counts.to_csv(os.path.join(OUTPUT_DIR, "driver_current_grid_counts.csv"))

print("\nPickup grid counts saved.")
print("Dropoff grid counts saved.")
print("Driver initial grid counts saved.")
print("Driver current grid counts saved.")

#Plotting functions

def save_hist(data, bins, title, xlabel, filename):
    """Save a histogram of the given data to a PNG file."""
    plt.figure(figsize=(8, 5))
    plt.hist(pd.Series(data).dropna(), bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def save_heatmap_from_crosstab(ct, title, filename):
    """Save a grid heatmap from a pandas crosstab to a PNG file."""
    plt.figure(figsize=(7, 5))
    plt.imshow(ct.values, origin="lower", aspect="auto")
    plt.colorbar(label="Count")
    plt.xticks(range(ct.shape[1]), [str(c) for c in ct.columns], rotation=45, ha="right")
    plt.yticks(range(ct.shape[0]), [str(i) for i in ct.index])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()



#Arrival histograms

rider_interarrivals_min = (
    pd.Series(riders["request_time"]).dropna().sort_values().diff().dropna() * 60
)
driver_interarrivals_min = (
    pd.Series(drivers["arrival_time"]).dropna().sort_values().diff().dropna() * 60
)

save_hist(
    rider_interarrivals_min,
    bins=50,
    title="Rider Interarrival Times",
    xlabel="Minutes",
    filename="rider_interarrival_hist.png"
)

save_hist(
    driver_interarrivals_min,
    bins=50,
    title="Driver Interarrival Times",
    xlabel="Minutes",
    filename="driver_interarrival_hist.png"
)


#Driver online duration histogram

save_hist(
    drivers["online_duration_hr"],
    bins=40,
    title="Driver Online Duration",
    xlabel="Hours",
    filename="driver_online_duration_hist.png"
)


#Trip time ratio histogram

save_hist(
    trip_ratio_valid["trip_time_ratio"],
    bins=50,
    title="Actual / Expected Trip Time Ratio",
    xlabel="Ratio",
    filename="trip_time_ratio_hist.png"
)


#Spatial heatmaps

save_heatmap_from_crosstab(
    pickup_grid_counts,
    title="Pickup Location Heatmap",
    filename="pickup_heatmap.png"
)

save_heatmap_from_crosstab(
    dropoff_grid_counts,
    title="Dropoff Location Heatmap",
    filename="dropoff_heatmap.png"
)

save_heatmap_from_crosstab(
    driver_init_grid_counts,
    title="Driver Initial Location Heatmap",
    filename="driver_init_heatmap.png"
)

save_heatmap_from_crosstab(
    driver_current_grid_counts,
    title="Driver Current Location Heatmap",
    filename="driver_current_heatmap.png"
)


#Calibration summary table

calibration_summary = pd.DataFrame([
    {
        "model_component": "Rider arrivals",
        "baseline_assumption": "Exponential(30/hour)",
        "evidence_from_data": f"Estimated rate = {rider_arrival_stats['rate_per_hour']:.3f}/hour, CV = {rider_arrival_stats['cv']:.3f}",
        "revised_assumption": f"Exponential({rider_arrival_stats['rate_per_hour']:.2f}/hour)"
    },
    {
        "model_component": "Driver arrivals",
        "baseline_assumption": "Exponential(3/hour)",
        "evidence_from_data": f"Estimated rate = {driver_arrival_stats['rate_per_hour']:.3f}/hour, CV = {driver_arrival_stats['cv']:.3f}",
        "revised_assumption": f"Exponential({driver_arrival_stats['rate_per_hour']:.2f}/hour)"
    },
    {
        "model_component": "Driver online duration",
        "baseline_assumption": "Uniform(5,8)",
        "evidence_from_data": (
            f"Observed min = {drivers['online_duration_hr'].min():.2f}, "
            f"mean = {drivers['online_duration_hr'].mean():.2f}, "
            f"max = {drivers['online_duration_hr'].max():.2f}"
        ),
        "revised_assumption": "Uniform(6,8) or empirical 6-8 distribution"
    },
    {
        "model_component": "Spatial distribution",
        "baseline_assumption": "Uniform over [0,20] x [0,20]",
        "evidence_from_data": (
            f"Pickup mean=({riders['pickup_x'].mean():.2f},{riders['pickup_y'].mean():.2f}), "
            f"Dropoff mean=({riders['dropoff_x'].mean():.2f},{riders['dropoff_y'].mean():.2f})"
        ),
        "revised_assumption": "Empirical grid-based spatial sampling"
    },
    {
        "model_component": "Trip time variability",
        "baseline_assumption": "Uniform(0.8μ,1.2μ)",
        "evidence_from_data": (
            f"Ratio mean={trip_ratio_valid['trip_time_ratio'].mean():.3f}, "
            f"p05={trip_ratio_valid['trip_time_ratio'].quantile(0.05):.3f}, "
            f"p95={trip_ratio_valid['trip_time_ratio'].quantile(0.95):.3f}"
        ),
        "revised_assumption": "Keep 20 mph mean speed; widen variability if needed"
    }
])

print("\n=== Calibration Summary ===")
print(calibration_summary)

calibration_summary.to_csv(os.path.join(OUTPUT_DIR, "calibration_summary.csv"), index=False)

print(f"\nAll outputs saved to: {OUTPUT_DIR}")