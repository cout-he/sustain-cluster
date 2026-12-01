"""Build time-indexed placement columns and hard resource constraints."""

import math
from bisect import bisect_right
from dataclasses import dataclass

from schedulers.milp_solver import ConstraintRow
from schedulers.resource_calendar import Window, fits, simulate_site, transfer_arrival_tick
from schedulers.state_snapshot import ceil_step
from utils.transmission_cost_loader import calculate_transmission_usage


@dataclass(frozen=True)
class Candidate:
    job_index: int
    site_index: int
    arrival_tick: int
    window: Window | None
    compute_kg: float
    network_kg: float

    @property
    def carbon_kg(self):
        return self.compute_kg + self.network_kg


def build_candidates(state, carbon, energy, delay_fn):
    sites_by_id = {site.site_id: site for site in state.sites}
    for job in state.jobs:
        origin = sites_by_id[job.origin_id]
        for index, site in enumerate(state.sites):
            if job.deadline_ns < state.now_ns and origin.site_id != site.site_id:
                continue  # The platform forces already expired jobs to the origin.
            local = origin.site_id == site.site_id
            delay = 0.0 if local else delay_fn(origin.location, site.location, state.cloud_provider, job.bandwidth_gb)
            arrival = transfer_arrival_tick(delay)
            window = None
            if fits(job.demand, site.capacity):
                window = simulate_site(site, ((arrival, job),), state.now_ns).windows.get(job.index)
            energy_kwh = energy.compute_kwh(site.site_id, job.demand, max(1, ceil_step(job.duration_ns)))
            network_kg = 0.0 if local else calculate_transmission_usage(job.bandwidth_gb, 0.0, carbon[job.origin_id])[2]
            yield Candidate(job.index, index, arrival, window, energy_kwh * carbon[site.site_id] / 1000, network_kg)


def constraint_rows(state, candidates, background):
    by_job = [[] for _ in state.jobs]
    by_site = [[] for _ in state.sites]
    for index, candidate in enumerate(candidates):
        by_job[candidate.job_index].append((index, 1.0))
        by_site[candidate.site_index].append((index, candidate))

    for columns in by_job:
        yield ConstraintRow(tuple(columns), 1.0, 1.0)

    for site_index, columns in enumerate(by_site):
        if not columns:
            continue
        calendar = background[site_index].availability
        background_ticks = [tick for tick, _ in calendar]
        ticks = set(background_ticks)
        for _, candidate in columns:
            ticks.add(candidate.window.start_tick)
            ticks.add(candidate.window.release_tick)
        for tick in sorted(ticks):
            active = [(index, c) for index, c in columns if c.window.start_tick <= tick < c.window.release_tick]
            if not active:
                continue
            available = calendar[bisect_right(background_ticks, tick) - 1][1]
            for dimension in range(3):
                row = tuple((index, state.jobs[c.job_index].demand[dimension]) for index, c in active
                            if state.jobs[c.job_index].demand[dimension] > 0.0)
                if row and math.fsum(value for _, value in row) > max(0.0, available[dimension]):
                    yield ConstraintRow(row, -math.inf, max(0.0, available[dimension]))
