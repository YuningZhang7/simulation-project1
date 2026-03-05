"""Scenario configurations for assignment B1 (Scenario Pack)."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ScenarioConfig:
    """Immutable configuration for a single simulation scenario."""
    name: str
    description: str
    rider_arrival_rate: float
    driver_arrival_rate: float
    rider_patience_rate: float
    driver_online_min: float
    driver_online_max: float
    average_speed: float
    trip_time_multiplier_low: float
    trip_time_multiplier_high: float
    spatial_sampling_mode: str


SCENARIOS: Dict[str, ScenarioConfig] = {
    "S0_baseline": ScenarioConfig(
        name="S0_baseline",
        description="Original assumptions from assignment brief.",
        rider_arrival_rate=30.0,
        driver_arrival_rate=3.0,
        rider_patience_rate=5.0,
        driver_online_min=5.0,
        driver_online_max=8.0,
        average_speed=20.0,
        trip_time_multiplier_low=0.8,
        trip_time_multiplier_high=1.2,
        spatial_sampling_mode="uniform",
    ),
    "S1_calibrated": ScenarioConfig(
        name="S1_calibrated",
        description="Data-calibrated assumptions from analysis outputs.",
        rider_arrival_rate=34.60,
        driver_arrival_rate=4.74,
        rider_patience_rate=5.0,
        driver_online_min=6.0,
        driver_online_max=8.0,
        average_speed=20.0,
        trip_time_multiplier_low=0.7,
        trip_time_multiplier_high=1.3,
        spatial_sampling_mode="empirical",
    ),
    "S2_improvement_driver_supply": ScenarioConfig(
        name="S2_improvement_driver_supply",
        description="Policy A: increase driver supply by 10% (e.g., incentive).",
        rider_arrival_rate=34.60,
        driver_arrival_rate=4.74 * 1.10,
        rider_patience_rate=5.0,
        driver_online_min=6.0,
        driver_online_max=8.0,
        average_speed=20.0,
        trip_time_multiplier_low=0.7,
        trip_time_multiplier_high=1.3,
        spatial_sampling_mode="empirical",
    ),
    "S3_improvement_traffic_ops": ScenarioConfig(
        name="S3_improvement_traffic_ops",
        description="Policy B: better operations reduce travel-time uncertainty.",
        rider_arrival_rate=34.60,
        driver_arrival_rate=4.74,
        rider_patience_rate=5.0,
        driver_online_min=6.0,
        driver_online_max=8.0,
        average_speed=22.0,
        trip_time_multiplier_low=0.8,
        trip_time_multiplier_high=1.2,
        spatial_sampling_mode="empirical",
    ),
}
