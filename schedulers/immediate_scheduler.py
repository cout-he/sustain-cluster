"""Immediate dispatch with hard SLA screening and full-batch queue validation."""

import math
from dataclasses import dataclass, replace
from time import perf_counter

from data.network_cost.network_delay import get_transmission_delay
from schedulers.candidate_builder import build_candidates, constraint_rows
from schedulers.milp_solver import SolverResult, solve_binary
from schedulers.resource_calendar import Window, simulate_site


@dataclass(frozen=True)
class Decision:
    actions: tuple[int, ...]
    windows: tuple[Window | None, ...]
    attempts: tuple[SolverResult, ...]
    fallback_reason: str | None
    predicted_late: int
    elapsed_s: float
    predicted_network_carbon_kg: tuple[float, ...]
    predicted_compute_carbon_kg: tuple[float, ...]
    validation_rounds: int


def evaluate_batch(state, selected):
    arrivals = [[] for _ in state.sites]
    for c in selected:
        arrivals[c.site_index].append((c.arrival_tick, state.jobs[c.job_index]))
    runs = tuple(simulate_site(site, arrivals[i], state.now_ns) for i, site in enumerate(state.sites))
    return tuple(runs[c.site_index].windows.get(c.job_index) for c in selected)


def earliest_finish(state, choices, *, deadline=None):
    """Choose each task in release order, counting existing and prior batch arrivals."""
    arrivals = [[] for _ in state.sites]
    selected = []
    for job in state.jobs:
        estimates = []
        for c in choices[job.index]:
            if deadline is not None and perf_counter() >= deadline:
                raise TimeoutError("Earliest-finish fallback reached the decision budget")
            existing = arrivals[c.site_index]
            window = simulate_site(state.sites[c.site_index], (*existing, (c.arrival_tick, job)),
                                   state.now_ns).windows.get(job.index)
            if window is not None:
                estimates.append((window.finish_ns, c.carbon_kg, c.site_index, c))
        if estimates:
            chosen = min(estimates, key=lambda option: option[:3])[3]
        else:
            chosen = next(c for c in choices[job.index] if state.sites[c.site_index].site_id == job.origin_id)
        selected.append(chosen)
        arrivals[chosen.site_index].append((chosen.arrival_tick, job))
    return tuple(selected)


class ImmediateScheduler:
    def __init__(self, energy, *, backend, fallback_backend, time_limit_s, mip_rel_gap,
                 max_refinements, delay_fn=get_transmission_delay):
        if time_limit_s <= 0 or max_refinements < 0 or mip_rel_gap < 0:
            raise ValueError("Expected a positive time limit and nonnegative gap/refinement count")
        self.energy = energy
        self.backend = backend
        self.fallback_backend = fallback_backend
        self.time_limit_s = time_limit_s
        self.mip_rel_gap = mip_rel_gap
        self.max_refinements = max_refinements
        self.delay_fn = delay_fn

    def decide(self, state, carbon):
        began = perf_counter()
        if not state.jobs:
            return Decision((), (), (), None, 0, 0.0, (), (), 0)
        all_candidates = tuple(build_candidates(state, carbon, self.energy, self.delay_fn))
        by_job = [[] for _ in state.jobs]
        for c in all_candidates:
            by_job[c.job_index].append(c)
        background = tuple(simulate_site(site, (), state.now_ns) for site in state.sites)
        attempts = []
        rounds = 0
        feasible = None
        reason = "no_sla_candidate"
        pool = all_candidates
        backend = self.backend
        for _ in range(self.max_refinements + 1):
            candidates = tuple(c for c in pool if c.window is not None
                               and c.window.finish_ns <= state.jobs[c.job_index].deadline_ns)
            if len({c.job_index for c in candidates}) != len(state.jobs):
                break
            rows = tuple(constraint_rows(state, candidates, background))
            remaining = self.time_limit_s - (perf_counter() - began)
            if remaining <= 0:
                reason = "decision_time_limit"
                break
            costs = tuple(c.carbon_kg for c in candidates)
            result = solve_binary(costs, rows, backend=backend, time_limit_s=remaining,
                                  mip_rel_gap=self.mip_rel_gap)
            attempts.append(result)
            if result.status in ("unavailable", "error") and self.fallback_backend and backend != self.fallback_backend:
                backend = self.fallback_backend
                remaining = self.time_limit_s - (perf_counter() - began)
                if remaining > 0:
                    result = solve_binary(costs, rows, backend=backend, time_limit_s=remaining,
                                          mip_rel_gap=self.mip_rel_gap)
                    attempts.append(result)
            if result.selection is None:
                reason = "solver_" + result.status
                break

            selected = tuple(sorted((candidates[i] for i in result.selection), key=lambda c: c.job_index))
            if tuple(c.job_index for c in selected) != tuple(range(len(state.jobs))):
                reason = "invalid_integer_assignment"
                break
            actual = evaluate_batch(state, selected)
            rounds += 1
            if all(w is not None and w.finish_ns <= job.deadline_ns for w, job in zip(actual, state.jobs)):
                cost = math.fsum(c.carbon_kg for c in selected)
                if feasible is None or cost < feasible[0]:
                    feasible = cost, selected, actual
                if actual == tuple(c.window for c in selected):
                    if feasible[0] < cost:
                        _, best, windows = feasible
                        return self._decision(state, best, windows, attempts,
                                              "verified_incumbent_lower_carbon", began, rounds)
                    return self._decision(state, selected, actual, attempts, None, began, rounds)

            reason = "queue_validation_changed_intervals"
            revised = {(c.job_index, c.site_index): w for c, w in zip(selected, actual)}
            pool = tuple(replace(c, window=revised[c.job_index, c.site_index])
                         if (c.job_index, c.site_index) in revised else c for c in pool)

        if feasible is not None:
            _, selected, actual = feasible
            return self._decision(state, selected, actual, attempts, "verified_incumbent_" + reason, began, rounds)
        selected = earliest_finish(state, by_job)
        return self._decision(state, selected, evaluate_batch(state, selected), attempts, reason, began, rounds)

    @staticmethod
    def _decision(state, selected, windows, attempts, reason, began, rounds):
        return Decision(
            tuple(c.site_index + 1 for c in selected), windows, tuple(attempts), reason,
            sum(w is None or w.finish_ns > job.deadline_ns for w, job in zip(windows, state.jobs)),
            perf_counter() - began,
            tuple(c.network_kg for c in selected),
            tuple(c.compute_kg if w is not None else 0.0 for c, w in zip(selected, windows)),
            rounds,
        )
