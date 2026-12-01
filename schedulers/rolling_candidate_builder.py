"""Expand instantaneous placement into dispatch-time and site alternatives."""

from dataclasses import dataclass, replace
from time import perf_counter

from schedulers.candidate_builder import Candidate
from schedulers.resource_calendar import fits, simulate_site, transfer_arrival_tick
from schedulers.state_snapshot import STEP_NS
from utils.transmission_cost_loader import calculate_transmission_usage


@dataclass(frozen=True)
class RollingCandidate(Candidate):
    dispatch_tick: int


class CarbonCosts:
    def __init__(self, energy, forecast):
        self.energy = energy
        self.forecast = forecast
        self.prefix = {}

    def compute(self, site_id, job, window):
        if window is None:
            return 0.0
        prefix = self.prefix.setdefault(site_id, [0.0])
        while len(prefix) <= window.release_tick:
            prefix.append(prefix[-1] + self.forecast.intensity(site_id, len(prefix) - 1))
        intensity_sum = prefix[window.release_tick] - prefix[window.start_tick]
        return self.energy.compute_kwh(site_id, job.demand, 1) * intensity_sum / 1000

    def network(self, site_id, job, tick):
        if site_id == job.origin_id:
            return 0.0
        return calculate_transmission_usage(job.bandwidth_gb, 0.0,
                                            self.forecast.intensity(job.origin_id, tick))[2]


def build_rolling_candidates(state, forecast, energy, horizon_steps, delay_fn, *, costs=None, deadline=None):
    costs = costs if costs is not None else CarbonCosts(energy, forecast)
    sites_by_id = {site.site_id: site for site in state.sites}
    for job in state.jobs:
        origin = sites_by_id[job.origin_id]
        for site_index, site in enumerate(state.sites):
            if not fits(job.demand, site.capacity):
                continue
            delay = 0 if origin.site_id == site.site_id else delay_fn(
                origin.location, site.location, state.cloud_provider, job.bandwidth_gb,
            )
            transit_ticks = transfer_arrival_tick(delay)
            latest_arrival = (job.deadline_ns - state.now_ns - job.duration_ns) // STEP_NS
            for tick in range(min(horizon_steps, latest_arrival - transit_ticks + 1)):
                if deadline is not None and perf_counter() >= deadline:
                    raise TimeoutError("Candidate generation reached the decision budget")
                arrival = tick + transit_ticks
                window = simulate_site(site, ((arrival, job),), state.now_ns).windows.get(job.index)
                if window is None or window.finish_ns > job.deadline_ns:
                    continue
                yield RollingCandidate(job.index, site_index, arrival, window,
                                       costs.compute(site.site_id, job, window),
                                       costs.network(site.site_id, job, tick), tick)


def validate_plan(state, selected, *, deadline=None):
    arrivals = [[] for _ in state.sites]
    # At each site, old in-transit deliveries are already in its snapshot. Among this
    # plan's jobs due on the same tick, earlier dispatches were inserted into transit
    # earlier. Same-tick short transfers join after those deliveries.
    for candidate in sorted(selected, key=lambda c: (c.dispatch_tick, c.job_index)):
        arrivals[candidate.site_index].append((candidate.arrival_tick, state.jobs[candidate.job_index]))
    runs = []
    for i, site in enumerate(state.sites):
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("Queue validation reached the decision budget")
        runs.append(simulate_site(site, arrivals[i], state.now_ns))
    return tuple(runs[c.site_index].windows.get(c.job_index) for c in selected)


def update_windows(state, pool, selected, windows, costs):
    revised = {(c.job_index, c.site_index, c.dispatch_tick): w for c, w in zip(selected, windows, strict=True)}
    for candidate in pool:
        key = candidate.job_index, candidate.site_index, candidate.dispatch_tick
        if key not in revised:
            yield candidate
            continue
        window = revised[key]
        job, site = state.jobs[candidate.job_index], state.sites[candidate.site_index]
        if window is not None and window.finish_ns <= job.deadline_ns:
            yield replace(candidate, window=window, compute_kg=costs.compute(site.site_id, job, window))
