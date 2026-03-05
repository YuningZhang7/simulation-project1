"""Discrete-event simulation of the BoxCar ride-sharing system in Squareshire.

This module implements the core DES engine including entity classes (Driver,
Rider, Event), the simulation state, event handlers (arrival, abandon, pickup,
dropoff, offline), greedy nearest-neighbour matching, and KPI reporting.
"""

import math
import heapq
import random
import csv
import os
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple


@dataclass
class SimulationStats:
    """Accumulates per-event statistics throughout a simulation run."""
    
    # Basic counts
    
    total_riders_arrived: int = 0
    total_drivers_arrived: int = 0
    served_riders: int = 0
    abandoned_riders: int = 0
    drivers_went_offline: int = 0

    
    # Cumulative totals
    
    total_wait_to_match: float = 0.0
    total_wait_to_pickup: float = 0.0
    total_pickup_distance: float = 0.0
    total_trip_distance: float = 0.0
    total_driver_busy_time: float = 0.0
    total_driver_idle_time: float = 0.0

    
    # Rider time records
    
    rider_arrival_time: Dict[int, float] = field(default_factory=dict)
    rider_match_time: Dict[int, float] = field(default_factory=dict)
    rider_pickup_time: Dict[int, float] = field(default_factory=dict)
    rider_dropoff_time: Dict[int, float] = field(default_factory=dict)
    rider_abandon_time: Dict[int, float] = field(default_factory=dict)

    
    # Driver time records
    
    driver_online_time: Dict[int, float] = field(default_factory=dict)
    driver_last_idle_start: Dict[int, float] = field(default_factory=dict)
    driver_busy_start: Dict[int, float] = field(default_factory=dict)
    driver_offline_time: Dict[int, float] = field(default_factory=dict)

    # Optional per-event samples
    rider_wait_samples: List[float] = field(default_factory=list)
    rider_pickup_wait_samples: List[float] = field(default_factory=list)
    pickup_distance_samples: List[float] = field(default_factory=list)
    trip_distance_samples: List[float] = field(default_factory=list)

    
    # Rider-related event recording
    
    def record_rider_arrival(self, rider_id: int, t: float) -> None:
        """Record a new rider entering the system."""
        self.total_riders_arrived += 1
        self.rider_arrival_time[rider_id] = t

    def record_rider_matched(
        self,
        rider_id: int,
        t: float,
        pickup_distance: Optional[float] = None
    ) -> None:
        """Record rider matched with a driver; accumulate wait and pickup distance."""
        self.rider_match_time[rider_id] = t

        if rider_id in self.rider_arrival_time:
            wait = t - self.rider_arrival_time[rider_id]
            self.total_wait_to_match += wait
            self.rider_wait_samples.append(wait)

        if pickup_distance is not None:
            self.total_pickup_distance += pickup_distance
            self.pickup_distance_samples.append(pickup_distance)

    def record_rider_picked_up(self, rider_id: int, t: float) -> None:
        """Record rider picked up by driver; accumulate pickup wait time."""
        self.rider_pickup_time[rider_id] = t

        if rider_id in self.rider_arrival_time:
            pickup_wait = t - self.rider_arrival_time[rider_id]
            self.total_wait_to_pickup += pickup_wait
            self.rider_pickup_wait_samples.append(pickup_wait)

    def record_rider_dropped_off(
        self,
        rider_id: int,
        t: float,
        trip_distance: Optional[float] = None
    ) -> None:
        """Record rider successfully dropped off at destination."""
        # Avoid double counting
        if rider_id not in self.rider_dropoff_time:
            self.rider_dropoff_time[rider_id] = t
            self.served_riders += 1

            if trip_distance is not None:
                self.total_trip_distance += trip_distance
                self.trip_distance_samples.append(trip_distance)

    def record_rider_abandoned(self, rider_id: int, t: float) -> None:
        """Record rider who abandoned due to patience expiry."""
        # Avoid double counting
        if rider_id not in self.rider_abandon_time and rider_id not in self.rider_dropoff_time:
            self.rider_abandon_time[rider_id] = t
            self.abandoned_riders += 1

    
    # Driver-related event recording
    
    def record_driver_arrival(self, driver_id: int, t: float) -> None:
        """Record a new driver coming online."""
        self.total_drivers_arrived += 1
        self.driver_online_time[driver_id] = t
        self.driver_last_idle_start[driver_id] = t

    def record_driver_matched(self, driver_id: int, t: float) -> None:
        """Record driver assigned to a rider; settle idle time."""
        # Driver transitions from idle to busy; settle idle time first
        if driver_id in self.driver_last_idle_start:
            idle_time = t - self.driver_last_idle_start[driver_id]
            if idle_time >= 0:
                self.total_driver_idle_time += idle_time
            del self.driver_last_idle_start[driver_id]

        self.driver_busy_start[driver_id] = t

    def record_driver_trip_completed(self, driver_id: int, t: float) -> None:
        """Record driver completing a trip; settle busy time."""
        # Driver transitions from busy to idle; settle busy time
        if driver_id in self.driver_busy_start:
            busy_time = t - self.driver_busy_start[driver_id]
            if busy_time >= 0:
                self.total_driver_busy_time += busy_time
            del self.driver_busy_start[driver_id]

        self.driver_last_idle_start[driver_id] = t

    def record_driver_offline(self, driver_id: int, t: float) -> None:
        """Record driver going offline; settle any remaining idle/busy time."""
        # Avoid double counting
        if driver_id in self.driver_offline_time:
            return

        self.drivers_went_offline += 1
        self.driver_offline_time[driver_id] = t

        # If driver was idle before going offline, settle remaining idle time
        if driver_id in self.driver_last_idle_start:
            idle_time = t - self.driver_last_idle_start[driver_id]
            if idle_time >= 0:
                self.total_driver_idle_time += idle_time
            del self.driver_last_idle_start[driver_id]

        # If driver was busy when going offline, settle remaining busy time
        if driver_id in self.driver_busy_start:
            busy_time = t - self.driver_busy_start[driver_id]
            if busy_time >= 0:
                self.total_driver_busy_time += busy_time
            del self.driver_busy_start[driver_id]

    
    # End-of-simulation finalization
    
    def finalize(self, simulation_end_time: float, idle_drivers: int, waiting_riders: int) -> None:
        """Settle remaining time for all active drivers at simulation end."""
        # Settle remaining idle time for drivers still online and idle
        for driver_id, idle_start in list(self.driver_last_idle_start.items()):
            idle_time = simulation_end_time - idle_start
            if idle_time >= 0:
                self.total_driver_idle_time += idle_time
            del self.driver_last_idle_start[driver_id]

        # Settle remaining busy time for drivers still online and busy
        for driver_id, busy_start in list(self.driver_busy_start.items()):
            busy_time = simulation_end_time - busy_start
            if busy_time >= 0:
                self.total_driver_busy_time += busy_time
            del self.driver_busy_start[driver_id]

        self._idle_drivers_at_end = idle_drivers
        self._waiting_riders_at_end = waiting_riders
        self._simulation_end_time = simulation_end_time

    
    # Print summary report
    
    def print_summary(self) -> None:
        """Print a formatted summary of all collected statistics."""
        num_matched = len(self.rider_wait_samples)
        num_picked_up = len(self.rider_pickup_wait_samples)
        num_with_pickup_dist = len(self.pickup_distance_samples)
        num_with_trip_dist = len(self.trip_distance_samples)

        avg_wait_to_match = (
            self.total_wait_to_match / num_matched
            if num_matched > 0 else 0.0
        )
        avg_wait_to_pickup = (
            self.total_wait_to_pickup / num_picked_up
            if num_picked_up > 0 else 0.0
        )
        avg_pickup_distance = (
            self.total_pickup_distance / num_with_pickup_dist
            if num_with_pickup_dist > 0 else 0.0
        )
        avg_trip_distance = (
            self.total_trip_distance / num_with_trip_dist
            if num_with_trip_dist > 0 else 0.0
        )

        finalized_riders = self.served_riders + self.abandoned_riders
        unresolved_riders = max(0, self.total_riders_arrived - finalized_riders)

        abandonment_rate = (
            self.abandoned_riders / finalized_riders
            if finalized_riders > 0 else 0.0
        )
        service_rate = (
            self.served_riders / finalized_riders
            if finalized_riders > 0 else 0.0
        )
        unresolved_rate = (
            unresolved_riders / self.total_riders_arrived
            if self.total_riders_arrived > 0 else 0.0
        )

        driver_total_time = self.total_driver_busy_time + self.total_driver_idle_time
        avg_driver_utilization = (
            self.total_driver_busy_time / driver_total_time
            if driver_total_time > 0 else 0.0
        )

        print("\n" + "=" * 55)
        print("Simulation summary")
        print("=" * 55)
        print(f"Total riders arrived       : {self.total_riders_arrived}")
        print(f"Total drivers arrived      : {self.total_drivers_arrived}")
        print(f"Served riders              : {self.served_riders}")
        print(f"Abandoned riders           : {self.abandoned_riders}")
        print(f"Finalized riders           : {finalized_riders}")
        print(f"Unresolved riders          : {unresolved_riders}")
        print(f"Drivers went offline       : {self.drivers_went_offline}")
        print(f"Service rate (finalized)   : {service_rate:.2%}")
        print(f"Abandonment rate (finalized): {abandonment_rate:.2%}")
        print(f"Unresolved rate            : {unresolved_rate:.2%}")
        print(f"Average wait to match      : {avg_wait_to_match:.3f}")
        print(f"Average wait to pickup     : {avg_wait_to_pickup:.3f}")
        print(f"Average pickup distance    : {avg_pickup_distance:.3f}")
        print(f"Average trip distance      : {avg_trip_distance:.3f}")
        print(f"Total driver busy time     : {self.total_driver_busy_time:.3f}")
        print(f"Total driver idle time     : {self.total_driver_idle_time:.3f}")
        print(f"Average driver utilization : {avg_driver_utilization:.2%}")
        print(f"Idle drivers at end        : {getattr(self, '_idle_drivers_at_end', 0)}")
        print(f"Waiting riders at end      : {getattr(self, '_waiting_riders_at_end', 0)}")
        print(f"Simulation end time        : {getattr(self, '_simulation_end_time', 0.0):.3f}")
        print("=" * 55)



#Global parameters

SQUARE_SIZE = 20.0

#calibrated parameters from data analysis
RIDER_ARRIVAL_RATE = 34.60
DRIVER_ARRIVAL_RATE = 4.74
RIDER_PATIENCE_RATE = 5.0

DRIVER_ONLINE_MIN = 6.0
DRIVER_ONLINE_MAX = 8.0

AVERAGE_SPEED = 20.0
TRIP_TIME_MULTIPLIER_LOW = 0.7
TRIP_TIME_MULTIPLIER_HIGH = 1.3

BASE_FARE = 3.0
FARE_PER_MILE = 2.0
PETROL_COST_PER_MILE = 0.2

SIMULATION_HORIZON = 50.0

# Spatial sampling mode:
# "uniform": sample coordinates uniformly on [0, 20] x [0, 20]
#  "empirical": sample from calibrated grid counts in analysis_outputs
SPATIAL_SAMPLING_MODE = "uniform"
SPATIAL_DATA_DIR = "analysis_outputs"

PICKUP_GRID_COUNTS_FILE = os.path.join(SPATIAL_DATA_DIR, "pickup_grid_counts.csv")
DROPOFF_GRID_COUNTS_FILE = os.path.join(SPATIAL_DATA_DIR, "dropoff_grid_counts.csv")
DRIVER_INIT_GRID_COUNTS_FILE = os.path.join(SPATIAL_DATA_DIR, "driver_init_grid_counts.csv")

_EMPIRICAL_SPATIAL_TABLES: Optional[Dict[str, List[Tuple[float, float, float, float, float]]]] = None



#Event type constants

RIDER_ARRIVAL = "rider_arrival"
DRIVER_ARRIVAL = "driver_arrival"
RIDER_ABANDON = "rider_abandon"
PICKUP_COMPLETE = "pickup_complete"
DROPOFF_COMPLETE = "dropoff_complete"
DRIVER_OFFLINE_CHECK = "driver_offline_check"



#Utility functions

def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    """Return Euclidean distance in miles."""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def sample_uniform_location() -> Tuple[float, float]:
    """Sample a location uniformly in Squareshire."""
    x = random.uniform(0, SQUARE_SIZE)
    y = random.uniform(0, SQUARE_SIZE)
    return x, y


def _parse_bin_interval(label: str) -> Tuple[float, float]:
    """
    Parse interval strings like "(-0.001, 5.0]" into numeric bounds.
    """
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(label))
    if len(nums) < 2:
        raise ValueError(f"Invalid interval label: {label!r}")
    low = float(nums[0])
    high = float(nums[1])
    return low, high


def _load_grid_cells(path: str, y_key: str) -> List[Tuple[float, float, float, float, float]]:
    """
    Load weighted grid cells from a crosstab CSV exported by calibration script.
    Returns list of (x_low, x_high, y_low, y_high, weight).
    """
    cells: List[Tuple[float, float, float, float, float]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) < 2:
            return cells

        x_labels = reader.fieldnames[1:]
        for row in reader:
            y_low, y_high = _parse_bin_interval(row[y_key])
            for x_label in x_labels:
                raw = row.get(x_label, "0")
                weight = float(raw) if raw not in ("", None) else 0.0
                if weight <= 0:
                    continue
                x_low, x_high = _parse_bin_interval(x_label)
                cells.append((x_low, x_high, y_low, y_high, weight))
    return cells


def _load_empirical_spatial_tables() -> Dict[str, List[Tuple[float, float, float, float, float]]]:
    """
    Lazily load all empirical spatial tables once.
    If files are missing/invalid, return empty tables and fallback to uniform sampling.
    """
    tables: Dict[str, List[Tuple[float, float, float, float, float]]] = {
        "rider_origin": [],
        "rider_destination": [],
        "driver_initial": [],
    }
    try:
        tables["rider_origin"] = _load_grid_cells(PICKUP_GRID_COUNTS_FILE, "pickup_y_bin")
        tables["rider_destination"] = _load_grid_cells(DROPOFF_GRID_COUNTS_FILE, "dropoff_y_bin")
        tables["driver_initial"] = _load_grid_cells(DRIVER_INIT_GRID_COUNTS_FILE, "init_y_bin")
    except (FileNotFoundError, OSError, ValueError):
        # Keep tables empty and let sampler fallback to uniform.
        pass
    return tables


def _get_empirical_spatial_tables() -> Dict[str, List[Tuple[float, float, float, float, float]]]:
    """Return cached empirical spatial tables, loading them on first call."""
    global _EMPIRICAL_SPATIAL_TABLES
    if _EMPIRICAL_SPATIAL_TABLES is None:
        _EMPIRICAL_SPATIAL_TABLES = _load_empirical_spatial_tables()
    return _EMPIRICAL_SPATIAL_TABLES


def _sample_from_cells(cells: List[Tuple[float, float, float, float, float]]) -> Tuple[float, float]:
    """Sample a (x, y) location from weighted grid cells using roulette selection."""
    total_weight = sum(cell[4] for cell in cells)
    if total_weight <= 0:
        return sample_uniform_location()

    pick = random.uniform(0.0, total_weight)
    cumulative = 0.0
    chosen = cells[-1]
    for cell in cells:
        cumulative += cell[4]
        if pick <= cumulative:
            chosen = cell
            break

    x_low, x_high, y_low, y_high, _ = chosen
    x = random.uniform(max(0.0, x_low), min(SQUARE_SIZE, x_high))
    y = random.uniform(max(0.0, y_low), min(SQUARE_SIZE, y_high))
    return x, y


def sample_spatial_location(kind: str) -> Tuple[float, float]:
    """
    Sample location according to current spatial mode.
    kind: one of {"rider_origin", "rider_destination", "driver_initial"}.
    """
    if SPATIAL_SAMPLING_MODE != "empirical":
        return sample_uniform_location()

    tables = _get_empirical_spatial_tables()
    cells = tables.get(kind, [])
    if not cells:
        return sample_uniform_location()
    return _sample_from_cells(cells)


def expected_travel_time(distance_miles: float) -> float:
    """Expected travel time in hours."""
    return distance_miles / AVERAGE_SPEED


def sample_actual_travel_time(distance_miles: float) -> float:
    """
    Sample actual travel time in hours:
    U(low * mu, high * mu), where mu = distance / speed
    """
    mu = expected_travel_time(distance_miles)
    low = TRIP_TIME_MULTIPLIER_LOW * mu
    high = TRIP_TIME_MULTIPLIER_HIGH * mu
    return random.uniform(low, high)



# 4. Entity classes

@dataclass
class Driver:
    """A BoxCar driver entity with location, status, and earnings tracking."""
    driver_id: int
    status: str                    # "idle", "busy", "offline"
    x: float
    y: float
    arrival_time: float
    planned_offline_time: float

    assigned_rider_id: Optional[int] = None

    trips_completed: int = 0
    revenue: float = 0.0
    petrol_cost: float = 0.0
    total_pickup_distance: float = 0.0
    total_trip_distance: float = 0.0

    total_busy_time: float = 0.0
    total_idle_time: float = 0.0

    last_state_change_time: float = 0.0
    wants_to_go_offline: bool = False


@dataclass
class Rider:
    """A rider entity with origin, destination, patience, and trip tracking."""
    rider_id: int
    status: str                    # "waiting", "matched", "picked_up", "completed", "abandoned"

    request_time: float
    origin_x: float
    origin_y: float
    dest_x: float
    dest_y: float
    patience_deadline: float

    matched_driver_id: Optional[int] = None
    pickup_time: Optional[float] = None
    dropoff_time: Optional[float] = None

    pickup_distance: Optional[float] = None
    trip_distance: Optional[float] = None


@dataclass(order=True)
class Event:
    """A single event in the future event list, ordered by (time, priority)."""
    event_time: float
    priority: int
    event_type: str = field(compare=False)

    rider_id: Optional[int] = field(default=None, compare=False)
    driver_id: Optional[int] = field(default=None, compare=False)
    info: dict = field(default_factory=dict, compare=False)



# 5. System state

@dataclass
class SimulationState:
    """Mutable state of the simulation: entity registries, queues, and accumulators."""
    current_time: float = 0.0

    next_rider_id: int = 1
    next_driver_id: int = 1

    riders: Dict[int, Rider] = field(default_factory=dict)
    drivers: Dict[int, Driver] = field(default_factory=dict)

    waiting_riders: List[int] = field(default_factory=list)
    idle_drivers: List[int] = field(default_factory=list)
    busy_drivers: List[int] = field(default_factory=list)
    offline_drivers: List[int] = field(default_factory=list)

    completed_riders: List[int] = field(default_factory=list)
    abandoned_riders: List[int] = field(default_factory=list)

    event_list: List[Event] = field(default_factory=list)

    num_matches: int = 0
    total_rider_wait_time: float = 0.0
    total_system_time: float = 0.0

    total_revenue: float = 0.0
    total_petrol_cost: float = 0.0

    area_num_waiting_riders: float = 0.0
    area_num_idle_drivers: float = 0.0

    last_event_time: float = 0.0



# 6. Main simulation model

class SimulationModel:
    """Main DES engine: initialises entities, processes events, and reports KPIs."""

    def __init__(self, horizon: float = SIMULATION_HORIZON, seed: int = 42):
        self.horizon = horizon
        self.seed = seed
        random.seed(seed)
        self.state = SimulationState()
        self.stats = SimulationStats()

    
    # event calendar helpers
    
    def schedule_event(
        self,
        event_time: float,
        priority: int,
        event_type: str,
        rider_id: Optional[int] = None,
        driver_id: Optional[int] = None,
        info: Optional[dict] = None
    ):
        """Push a new event onto the min-heap future event list."""
        if info is None:
            info = {}

        event = Event(
            event_time=event_time,
            priority=priority,
            event_type=event_type,
            rider_id=rider_id,
            driver_id=driver_id,
            info=info
        )
        heapq.heappush(self.state.event_list, event)

    def pop_next_event(self) -> Event:
        """Pop and return the earliest event from the future event list."""
        return heapq.heappop(self.state.event_list)

    
    # initialization
    
    def initialize(self):
        """Reset state and schedule the first rider and driver arrival events."""
        self.state = SimulationState()
        self.stats = SimulationStats()
        random.seed(self.seed)

        # schedule first rider arrival
        first_rider_time = random.expovariate(RIDER_ARRIVAL_RATE)
        self.schedule_event(
            event_time=first_rider_time,
            priority=1,
            event_type=RIDER_ARRIVAL
        )

        # schedule first driver arrival
        first_driver_time = random.expovariate(DRIVER_ARRIVAL_RATE)
        self.schedule_event(
            event_time=first_driver_time,
            priority=1,
            event_type=DRIVER_ARRIVAL
        )

    
    # main run loop
    
    def run(self):
        """Execute the simulation until the horizon is reached."""
        self.initialize()

        while self.state.event_list:
            event = self.pop_next_event()

            if event.event_time > self.horizon:
                # Move clock through the final interval so area-based
                # time-persistent statistics are accumulated correctly.
                self.advance_time(self.horizon)
                break

            self.advance_time(event.event_time)
            self.handle_event(event)

        if self.state.current_time < self.horizon:
            self.advance_time(self.horizon)

        # End-of-simulation finalization
        self.stats.finalize(
            simulation_end_time=self.state.current_time,
            idle_drivers=len(self.state.idle_drivers),
            waiting_riders=len(self.state.waiting_riders)
        )

        self.print_final_report()

    def advance_time(self, new_time: float):
        """
        Update time-persistent statistics before moving clock.
        """
        dt = new_time - self.state.current_time
        if dt < 0:
            raise ValueError("Event time moved backwards.")

        self.state.area_num_waiting_riders += len(self.state.waiting_riders) * dt
        self.state.area_num_idle_drivers += len(self.state.idle_drivers) * dt

        self.state.last_event_time = self.state.current_time
        self.state.current_time = new_time

    def handle_event(self, event: Event):
        """Dispatch an event to the appropriate handler by event type."""
        if event.event_type == RIDER_ARRIVAL:
            self.handle_rider_arrival(event)

        elif event.event_type == DRIVER_ARRIVAL:
            self.handle_driver_arrival(event)

        elif event.event_type == RIDER_ABANDON:
            self.handle_rider_abandon(event)

        elif event.event_type == PICKUP_COMPLETE:
            self.handle_pickup_complete(event)

        elif event.event_type == DROPOFF_COMPLETE:
            self.handle_dropoff_complete(event)

        elif event.event_type == DRIVER_OFFLINE_CHECK:
            self.handle_driver_offline_check(event)

        else:
            raise ValueError(f"Unknown event type: {event.event_type}")

    
    # event handlers
    
    def handle_rider_arrival(self, event: Event):
        """Create rider, schedule abandon deadline, and attempt immediate matching."""
        current_time = self.state.current_time

        #Create rider
        rider_id = self.state.next_rider_id
        self.state.next_rider_id += 1

        origin_x, origin_y = sample_spatial_location("rider_origin")
        dest_x, dest_y = sample_spatial_location("rider_destination")

        patience = random.expovariate(RIDER_PATIENCE_RATE)
        patience_deadline = current_time + patience

        rider = Rider(
            rider_id=rider_id,
            status="waiting",
            request_time=current_time,
            origin_x=origin_x,
            origin_y=origin_y,
            dest_x=dest_x,
            dest_y=dest_y,
            patience_deadline=patience_deadline
        )

        self.state.riders[rider_id] = rider
        self.state.waiting_riders.append(rider_id)

        # Stats: rider arrival
        self.stats.record_rider_arrival(rider_id, current_time)

        #Schedule abandon event
        self.schedule_event(
            event_time=patience_deadline,
            priority=2,
            event_type=RIDER_ABANDON,
            rider_id=rider_id
        )

        #Schedule next rider arrival
        next_arrival = current_time + random.expovariate(RIDER_ARRIVAL_RATE)
        self.schedule_event(
            event_time=next_arrival,
            priority=1,
            event_type=RIDER_ARRIVAL
        )

        print(f"[{current_time:.3f}] Rider {rider_id} arrived. Waiting riders = {len(self.state.waiting_riders)}")

        #Immediately try to match this rider
        self.try_match_for_rider(rider_id)

    def handle_driver_arrival(self, event: Event):
        """Create driver, schedule offline check, and attempt immediate matching."""
        current_time = self.state.current_time

        #Create driver
        driver_id = self.state.next_driver_id
        self.state.next_driver_id += 1

        x, y = sample_spatial_location("driver_initial")
        online_duration = random.uniform(DRIVER_ONLINE_MIN, DRIVER_ONLINE_MAX)
        planned_offline_time = current_time + online_duration

        driver = Driver(
            driver_id=driver_id,
            status="idle",
            x=x,
            y=y,
            arrival_time=current_time,
            planned_offline_time=planned_offline_time,
            last_state_change_time=current_time
        )

        self.state.drivers[driver_id] = driver
        self.state.idle_drivers.append(driver_id)

        # Stats: driver arrival
        self.stats.record_driver_arrival(driver_id, current_time)

        #Schedule offline check
        self.schedule_event(
            event_time=planned_offline_time,
            priority=3,
            event_type=DRIVER_OFFLINE_CHECK,
            driver_id=driver_id
        )

        #Schedule next driver arrival
        next_arrival = current_time + random.expovariate(DRIVER_ARRIVAL_RATE)
        self.schedule_event(
            event_time=next_arrival,
            priority=1,
            event_type=DRIVER_ARRIVAL
        )

        print(f"[{current_time:.3f}] Driver {driver_id} arrived. Idle drivers = {len(self.state.idle_drivers)}")

        #Immediately try to match this driver
        self.try_match_for_driver(driver_id)

    def handle_rider_abandon(self, event: Event):
        """If rider is still waiting, mark as abandoned and remove from queue."""
        rider_id = event.rider_id
        current_time = self.state.current_time

        if rider_id is None or rider_id not in self.state.riders:
            return

        rider = self.state.riders[rider_id]

        if rider.status == "waiting":
            rider.status = "abandoned"
            self.remove_id_from_list(self.state.waiting_riders, rider_id)
            self.state.abandoned_riders.append(rider_id)

            # Stats: rider abandon
            self.stats.record_rider_abandoned(rider_id, current_time)

            print(f"[{current_time:.3f}] Rider {rider_id} abandoned.")

    def handle_pickup_complete(self, event: Event):
        """Driver arrives at rider origin; update status and schedule dropoff."""
        rider_id = event.rider_id
        driver_id = event.driver_id
        current_time = self.state.current_time

        if rider_id is None or driver_id is None:
            return
        if rider_id not in self.state.riders or driver_id not in self.state.drivers:
            return

        rider = self.state.riders[rider_id]
        driver = self.state.drivers[driver_id]

        if rider.status != "matched" or driver.status != "busy":
            return

        rider.status = "picked_up"
        rider.pickup_time = current_time

        # Stats: picked up
        self.stats.record_rider_picked_up(rider_id, current_time)

        # Driver reaches rider's origin
        driver.x = rider.origin_x
        driver.y = rider.origin_y

        # Cumulative rider wait time
        self.state.total_rider_wait_time += current_time - rider.request_time

        # Schedule dropoff completion
        trip_distance = euclidean_distance(
            rider.origin_x, rider.origin_y,
            rider.dest_x, rider.dest_y
        )
        trip_time = sample_actual_travel_time(trip_distance)

        rider.trip_distance = trip_distance

        self.schedule_event(
            event_time=current_time + trip_time,
            priority=2,
            event_type=DROPOFF_COMPLETE,
            rider_id=rider_id,
            driver_id=driver_id
        )

        print(
            f"[{current_time:.3f}] Driver {driver_id} picked up Rider {rider_id}. "
            f"Trip distance = {trip_distance:.3f}"
        )

    def handle_dropoff_complete(self, event: Event):
        """Complete trip: settle fare/cost, then driver becomes idle or goes offline."""
        rider_id = event.rider_id
        driver_id = event.driver_id
        current_time = self.state.current_time

        if rider_id is None or driver_id is None:
            return
        if rider_id not in self.state.riders or driver_id not in self.state.drivers:
            return

        rider = self.state.riders[rider_id]
        driver = self.state.drivers[driver_id]

        if rider.status != "picked_up" or driver.status != "busy":
            return

        # Complete rider
        rider.status = "completed"
        rider.dropoff_time = current_time
        self.state.completed_riders.append(rider_id)

        # Driver completes the job and moves to destination
        driver.x = rider.dest_x
        driver.y = rider.dest_y

        # Driver local busy-time accounting
        driver.total_busy_time += current_time - driver.last_state_change_time
        driver.last_state_change_time = current_time

        # Revenue/cost accounting
        pickup_distance = rider.pickup_distance if rider.pickup_distance is not None else 0.0
        trip_distance = rider.trip_distance if rider.trip_distance is not None else 0.0

        fare = BASE_FARE + FARE_PER_MILE * trip_distance
        petrol = PETROL_COST_PER_MILE * (pickup_distance + trip_distance)

        driver.revenue += fare
        driver.petrol_cost += petrol
        driver.total_pickup_distance += pickup_distance
        driver.total_trip_distance += trip_distance
        driver.trips_completed += 1

        self.state.total_revenue += fare
        self.state.total_petrol_cost += petrol
        self.state.total_system_time += current_time - rider.request_time

        # Stats: trip completed
        self.stats.record_rider_dropped_off(rider_id, current_time, trip_distance=trip_distance)
        self.stats.record_driver_trip_completed(driver_id, current_time)

        # Clear assignment
        driver.assigned_rider_id = None
        self.remove_id_from_list(self.state.busy_drivers, driver_id)

        # Decide whether the driver goes offline or becomes idle
        if driver.wants_to_go_offline or current_time >= driver.planned_offline_time:
            driver.status = "offline"
            self.state.offline_drivers.append(driver_id)

            # Stats: driver offline
            self.stats.record_driver_offline(driver_id, current_time)

            print(f"[{current_time:.3f}] Driver {driver_id} dropped off Rider {rider_id} and went offline.")
        else:
            driver.status = "idle"
            self.state.idle_drivers.append(driver_id)
            print(f"[{current_time:.3f}] Driver {driver_id} dropped off Rider {rider_id} and became idle.")

            # Immediately try to match the now-idle driver
            self.try_match_for_driver(driver_id)

    def handle_driver_offline_check(self, event: Event):
        """If idle, go offline immediately; if busy, flag to go offline after trip."""
        driver_id = event.driver_id
        current_time = self.state.current_time

        if driver_id is None or driver_id not in self.state.drivers:
            return

        driver = self.state.drivers[driver_id]

        if driver.status == "idle":
            driver.status = "offline"
            self.remove_id_from_list(self.state.idle_drivers, driver_id)
            self.state.offline_drivers.append(driver_id)

            # Stats: driver offline
            self.stats.record_driver_offline(driver_id, current_time)

            print(f"[{current_time:.3f}] Driver {driver_id} went offline.")

        elif driver.status == "busy":
            # Busy driver: flag to go offline after completing current trip
            driver.wants_to_go_offline = True
            print(f"[{current_time:.3f}] Driver {driver_id} wants to go offline after current trip.")

    
    # matching helpers
    
    def remove_id_from_list(self, lst: List[int], entity_id: int):
        """Remove entity_id from a list if present."""
        if entity_id in lst:
            lst.remove(entity_id)

    def find_closest_idle_driver(self, rider_id: int) -> Optional[int]:
        """Return the idle driver nearest to the rider's origin, or None."""
        if rider_id not in self.state.riders or not self.state.idle_drivers:
            return None

        rider = self.state.riders[rider_id]
        best_driver_id = None
        best_distance = float("inf")

        for driver_id in self.state.idle_drivers:
            driver = self.state.drivers[driver_id]
            dist = euclidean_distance(driver.x, driver.y, rider.origin_x, rider.origin_y)
            if dist < best_distance:
                best_distance = dist
                best_driver_id = driver_id

        return best_driver_id

    def find_closest_waiting_rider(self, driver_id: int) -> Optional[int]:
        """Return the waiting rider nearest to the driver's location, or None."""
        if driver_id not in self.state.drivers or not self.state.waiting_riders:
            return None

        driver = self.state.drivers[driver_id]
        best_rider_id = None
        best_distance = float("inf")

        for rider_id in self.state.waiting_riders:
            rider = self.state.riders[rider_id]
            if rider.status != "waiting":
                continue

            dist = euclidean_distance(driver.x, driver.y, rider.origin_x, rider.origin_y)
            if dist < best_distance:
                best_distance = dist
                best_rider_id = rider_id

        return best_rider_id

    def match_driver_and_rider(self, driver_id: int, rider_id: int):
        """Assign an idle driver to a waiting rider and schedule pickup event."""
        current_time = self.state.current_time

        driver = self.state.drivers[driver_id]
        rider = self.state.riders[rider_id]

        if driver.status != "idle":
            return
        if rider.status != "waiting":
            return

        # Driver local idle-time accounting
        driver.total_idle_time += current_time - driver.last_state_change_time
        driver.last_state_change_time = current_time

        # Remove from logical sets
        self.remove_id_from_list(self.state.idle_drivers, driver_id)
        self.remove_id_from_list(self.state.waiting_riders, rider_id)
        self.state.busy_drivers.append(driver_id)

        # Update statuses
        driver.status = "busy"
        driver.assigned_rider_id = rider_id

        rider.status = "matched"
        rider.matched_driver_id = driver_id

        # Compute pickup travel
        pickup_distance = euclidean_distance(driver.x, driver.y, rider.origin_x, rider.origin_y)
        pickup_time = sample_actual_travel_time(pickup_distance)

        rider.pickup_distance = pickup_distance
        self.state.num_matches += 1

        # Stats: matched
        self.stats.record_rider_matched(rider_id, current_time, pickup_distance=pickup_distance)
        self.stats.record_driver_matched(driver_id, current_time)

        # Schedule pickup completion
        self.schedule_event(
            event_time=current_time + pickup_time,
            priority=2,
            event_type=PICKUP_COMPLETE,
            rider_id=rider_id,
            driver_id=driver_id
        )

        print(
            f"[{current_time:.3f}] Matched Driver {driver_id} with Rider {rider_id}. "
            f"Pickup distance = {pickup_distance:.3f}"
        )

    def try_match_for_rider(self, rider_id: int):
        """Attempt to match a newly arrived rider with the closest idle driver."""
        if rider_id not in self.state.riders:
            return

        rider = self.state.riders[rider_id]
        if rider.status != "waiting":
            return

        driver_id = self.find_closest_idle_driver(rider_id)
        if driver_id is not None:
            self.match_driver_and_rider(driver_id, rider_id)

    def try_match_for_driver(self, driver_id: int):
        """Attempt to match a newly idle driver with the closest waiting rider."""
        if driver_id not in self.state.drivers:
            return

        driver = self.state.drivers[driver_id]
        if driver.status != "idle":
            return

        rider_id = self.find_closest_waiting_rider(driver_id)
        if rider_id is not None:
            self.match_driver_and_rider(driver_id, rider_id)

    def print_final_report(self):
        """Print the end-of-simulation KPI report."""
        completed = len(self.state.completed_riders)
        abandoned = len(self.state.abandoned_riders)
        waiting = len(self.state.waiting_riders)
        idle = len(self.state.idle_drivers)
        busy = len(self.state.busy_drivers)
        offline = len(self.state.offline_drivers)

        total_riders = len(self.state.riders)
        total_drivers = len(self.state.drivers)

        matched_not_finished = total_riders - completed - abandoned - waiting

        finalized_riders = completed + abandoned
        unresolved_riders = total_riders - finalized_riders

        service_rate = completed / finalized_riders if finalized_riders > 0 else 0.0
        abandonment_rate = abandoned / finalized_riders if finalized_riders > 0 else 0.0
        unresolved_rate = unresolved_riders / total_riders if total_riders > 0 else 0.0
        match_rate = self.state.num_matches / total_riders if total_riders > 0 else 0.0

        # Compute avg wait to pickup only for completed riders
        total_wait_completed = sum(
            self.state.riders[rid].pickup_time - self.state.riders[rid].request_time
            for rid in self.state.completed_riders
            if self.state.riders[rid].pickup_time is not None
        )
        avg_wait = (
            total_wait_completed / completed
            if completed > 0 else 0.0
        )

        avg_revenue_per_completed_trip = (
            self.state.total_revenue / completed
            if completed > 0 else 0.0
        )

        avg_profit_per_completed_trip = (
            (self.state.total_revenue - self.state.total_petrol_cost) / completed
            if completed > 0 else 0.0
        )

        print("\n" + "=" * 60)
        print("Final simulation report")
        print("=" * 60)
        print(f"Current time                    : {self.state.current_time:.3f}")
        print(f"Simulation horizon             : {self.horizon:.3f}")
        print("-" * 60)
        print(f"Total riders created           : {total_riders}")
        print(f"Total drivers created          : {total_drivers}")
        print(f"Completed riders               : {completed}")
        print(f"Abandoned riders               : {abandoned}")
        print(f"Waiting riders                 : {waiting}")
        print(f"Matched but not finished riders: {matched_not_finished}")
        print(f"Unresolved riders total        : {unresolved_riders}")
        print("-" * 60)
        print(f"Idle drivers                   : {idle}")
        print(f"Busy drivers                   : {busy}")
        print(f"Offline drivers                : {offline}")
        print("-" * 60)
        print(f"Total matches                  : {self.state.num_matches}")
        print(f"Match rate                     : {match_rate:.2%}")
        print(f"Service rate (finalized)       : {service_rate:.2%}")
        print(f"Abandonment rate (finalized)   : {abandonment_rate:.2%}")
        print(f"Unresolved rate                : {unresolved_rate:.2%}")
        print("-" * 60)
        print(f"Total revenue                  : {self.state.total_revenue:.3f}")
        print(f"Total petrol cost              : {self.state.total_petrol_cost:.3f}")
        print(f"Net profit                     : {self.state.total_revenue - self.state.total_petrol_cost:.3f}")
        print(f"Average rider wait time        : {avg_wait:.3f}")
        print(f"Average revenue per completed  : {avg_revenue_per_completed_trip:.3f}")
        print(f"Average profit per completed   : {avg_profit_per_completed_trip:.3f}")
        print(f"Events left in FEL             : {len(self.state.event_list)}")
        print("=" * 60)

if __name__ == "__main__":
    model = SimulationModel(horizon=50, seed=123)
    model.run()
