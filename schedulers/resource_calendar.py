"""Predict the original site's queue transitions on the 15-minute grid."""

from collections import deque
from dataclasses import dataclass

import pandas as pd

from schedulers.state_snapshot import STEP_NS, Resources, Site, ceil_step


@dataclass(frozen=True)
class Window:
    start_tick: int
    release_tick: int
    finish_ns: int


@dataclass(frozen=True)
class SiteRun:
    windows: dict[int, Window]
    availability: tuple[tuple[int, Resources], ...]


def transfer_arrival_tick(delay_seconds):
    if delay_seconds < 0:
        raise ValueError("Negative transfer delay")
    if delay_seconds < 900:
        return 0
    return ceil_step(pd.Timedelta(seconds=delay_seconds).value)


def fits(demand, available):
    return all(request <= residual for request, residual in zip(demand, available))


def simulate_site(site: Site, incoming, now_ns):
    # Stable ordering preserves the original in-transit insertion order at equal ticks.
    arrivals = deque(sorted((*site.transit, *incoming), key=lambda entry: entry[0]))
    waiting = deque(site.queued)
    running = list(site.running)
    free = list(site.available)
    windows, availability = {}, []
    tick = 0

    while True:
        while arrivals and arrivals[0][0] == tick:
            _, arrived = arrivals.popleft()
            waiting.append(arrived)

        still_running = []
        for end, used in running:
            if end <= tick:
                for dimension in range(3):
                    free[dimension] += used[dimension]
            else:
                still_running.append((end, used))
        running = still_running

        for _ in range(len(waiting)):
            job = waiting.popleft()
            if not fits(job.demand, free):
                waiting.append(job)
                continue
            for dimension in range(3):
                free[dimension] -= job.demand[dimension]
            end = tick + max(1, ceil_step(job.duration_ns))
            running.append((end, job.demand))
            if job.index is not None:
                windows[job.index] = Window(tick, end, now_ns + tick * STEP_NS + job.duration_ns)

        availability.append((tick, tuple(free)))
        next_ticks = [end for end, _ in running]
        if arrivals:
            next_ticks.append(arrivals[0][0])
        if not next_ticks:
            return SiteRun(windows, tuple(availability))
        tick = min(next_ticks)
