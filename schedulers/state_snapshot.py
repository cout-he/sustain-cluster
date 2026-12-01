"""Copy scheduler-visible state and stream hourly carbon observations."""

import csv
import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


STEP_NS = 900_000_000_000
HOUR_NS = 4 * STEP_NS
Resources = tuple[float, float, float]


def ceil_step(offset_ns):
    return -(-offset_ns // STEP_NS)


@dataclass(frozen=True)
class Job:
    index: int | None
    origin_id: int
    demand: Resources
    duration_ns: int
    deadline_ns: int
    bandwidth_gb: float


@dataclass(frozen=True)
class Site:
    site_id: int
    location: str
    capacity: Resources
    available: Resources
    running: tuple[tuple[int, Resources], ...]
    queued: tuple[Job, ...]
    transit: tuple[tuple[int, Job], ...]


@dataclass(frozen=True)
class Snapshot:
    now_ns: int
    cloud_provider: str
    sites: tuple[Site, ...]
    jobs: tuple[Job, ...]


def demand(task):
    return float(task.cores_req), float(task.gpu_req), float(task.mem_req)


def copy_job(task, index=None):
    return Job(index, task.origin_dc_id, demand(task), pd.Timedelta(minutes=task.duration).value,
               pd.Timestamp(task.sla_deadline).value, float(task.bandwidth_gb))


def take_snapshot(env):
    cluster = env.cluster_manager
    now_ns = pd.Timestamp(env.current_time).value
    transit = {name: [] for name in cluster.datacenters}
    for arrival, task, name in cluster.in_transit_tasks:
        tick = max(0, ceil_step(pd.Timestamp(arrival).value - now_ns))
        transit[name].append((tick, copy_job(task)))

    sites = tuple(
        Site(
            dc.dc_id, dc.location,
            (dc.total_cores, dc.total_gpus, dc.total_mem_GB),
            (dc.available_cores, dc.available_gpus, dc.available_mem),
            tuple((max(0, ceil_step(pd.Timestamp(task.finish_time).value - now_ns)), demand(task))
                  for task in dc.running_tasks),
            tuple(copy_job(task) for task in dc.pending_tasks),
            tuple(transit[name]),
        )
        for name, dc in cluster.datacenters.items()
    )
    return Snapshot(now_ns, cluster.cloud_provider, sites,
                    tuple(copy_job(task, i) for i, task in enumerate(env.current_tasks)))


class HourlyCarbon:
    """Stream contiguous UTC source rows only up to the hour known at decision time."""

    def __init__(self, data_dir, locations, year):
        self.data_dir = Path(data_dir)
        self.locations = locations
        self.year = year
        self.next_hour = pd.Timestamp(year=year, month=1, day=1, tz="UTC").value
        self.values = {}
        self.files = ExitStack()

    def __enter__(self):
        try:
            self.readers = {
                site: csv.DictReader(self.files.enter_context(
                    (self.data_dir / "carbon_intensity" / location / str(self.year)
                     / f"{location}_{self.year}_hourly.csv").open(encoding="utf-8-sig", newline="")
                ))
                for site, location in self.locations.items()
            }
        except BaseException:
            self.files.close()
            raise
        return self

    def __exit__(self, *error):
        return self.files.__exit__(*error)

    def as_of(self, time):
        timestamp = pd.Timestamp(time)
        if timestamp.tzinfo is None:
            raise ValueError("Carbon decisions require a timezone-aware timestamp")
        timestamp = timestamp.tz_convert("UTC")
        hour = timestamp.floor("h").value
        if timestamp.year != self.year or hour < self.next_hour - HOUR_NS:
            raise ValueError("Carbon decisions require nondecreasing hours in the source year")

        while self.next_hour <= hour:
            values = {}
            for site, reader in self.readers.items():
                row = next(reader, None)
                if row is None:
                    raise ValueError(f"Missing hourly carbon row for site {site}")
                observed = pd.Timestamp(row["Datetime (UTC)"])
                value = float(row["Carbon Intensity gCO₂eq/kWh (direct)"])
                if observed.value != self.next_hour or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid hourly carbon row for site {site} at {observed}")
                values[site] = value
            self.values = values
            self.next_hour += HOUR_NS
        return self.values.copy()
