"""Replan unlocked work and execute only the first step of a checked MILP plan."""

import math
from dataclasses import dataclass
from time import perf_counter

from data.network_cost.network_delay import get_transmission_delay
from schedulers.candidate_builder import build_candidates, constraint_rows
from schedulers.immediate_scheduler import Decision, ImmediateScheduler, earliest_finish
from schedulers.milp_solver import ConstraintRow, solve_binary
from schedulers.resource_calendar import simulate_site
from schedulers.rolling_candidate_builder import (
    CarbonCosts, RollingCandidate, build_rolling_candidates, update_windows, validate_plan,
)


@dataclass(frozen=True)
class RollingDecision(Decision):
    planned_dispatch_ticks: tuple[int, ...]
    planned_actions: tuple[int, ...]
    attempt_phases: tuple[str, ...]


class RollingScheduler:
    def __init__(self, energy, *, backend, fallback_backend, time_limit_s, mip_rel_gap,
                 max_refinements, carbon_tolerance_kg, delay_fn=get_transmission_delay):
        if not math.isfinite(carbon_tolerance_kg) or carbon_tolerance_kg < 0:
            raise ValueError("Expected a finite nonnegative carbon tie tolerance")
        self.immediate = ImmediateScheduler(energy, backend=backend, fallback_backend=fallback_backend,
                                            time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap,
                                            max_refinements=max_refinements, delay_fn=delay_fn)
        self.energy = energy
        self.backend = backend
        self.fallback_backend = fallback_backend
        self.time_limit_s = time_limit_s
        self.mip_rel_gap = mip_rel_gap
        self.max_refinements = max_refinements
        self.carbon_tolerance_kg = carbon_tolerance_kg
        self.delay_fn = delay_fn

    def decide(self, state, forecast, horizon_steps):
        if not isinstance(horizon_steps, int) or horizon_steps < 1:
            raise ValueError("Expected a positive integer dispatch window")
        if not state.jobs:
            return RollingDecision((), (), (), None, 0, 0.0, (), (), 0, (), (), ())
        if horizon_steps == 1 and forecast.mode == "persistence":
            ci = {site.site_id: forecast.intensity(site.site_id, 0) for site in state.sites}
            immediate = self.immediate.decide(state, ci)
            return RollingDecision(**vars(immediate), planned_dispatch_ticks=(0,) * len(immediate.actions),
                                   planned_actions=immediate.actions, attempt_phases=("carbon",) * len(immediate.attempts))

        began = perf_counter()
        deadline = began + self.time_limit_s
        costs = CarbonCosts(self.energy, forecast)
        attempts, phases = [], []
        backend = self.backend
        rounds = 0
        verified = []

        def solve(objective, rows, phase):
            nonlocal backend
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("No budget left for a solve")
            result = solve_binary(objective, rows, backend=backend, time_limit_s=remaining,
                                  mip_rel_gap=self.mip_rel_gap if phase == "carbon" else 0.0)
            attempts.append(result)
            phases.append(phase)
            if result.status in ("unavailable", "error") and self.fallback_backend and backend != self.fallback_backend:
                backend = self.fallback_backend
                return solve(objective, rows, phase)
            return result

        reason = "no_sla_candidate"
        try:
            pool = tuple(build_rolling_candidates(state, forecast, self.energy, horizon_steps,
                                                  self.delay_fn, costs=costs, deadline=deadline))
            background = tuple(simulate_site(site, (), state.now_ns) for site in state.sites)
            for _ in range(self.max_refinements + 1):
                if len({c.job_index for c in pool}) != len(state.jobs):
                    break
                rows = tuple(constraint_rows(state, pool, background))
                objective = tuple(c.carbon_kg for c in pool)
                primary = solve(objective, rows, "carbon")
                if primary.selection is None:
                    reason = "solver_" + primary.status
                    break
                selected = self._selected(pool, primary.selection, len(state.jobs))
                windows = validate_plan(state, selected, deadline=deadline)
                rounds += 1
                feasible = all(w is not None and w.finish_ns <= j.deadline_ns for w, j in zip(windows, state.jobs))
                if feasible:
                    verified.append((selected, windows))
                if not feasible or windows != tuple(c.window for c in selected):
                    reason = "queue_validation_changed_intervals"
                    pool = tuple(update_windows(state, pool, selected, windows, costs))
                    continue

                if primary.status == "optimal" and any(c.dispatch_tick for c in selected):
                    limit = math.fsum(c.carbon_kg for c in selected) + self.carbon_tolerance_kg
                    bound = ConstraintRow(tuple(enumerate(objective)), -math.inf, limit)
                    tie = solve(tuple(c.dispatch_tick for c in pool), (*rows, bound), "earlier")
                    if tie.selection is not None:
                        earlier = self._selected(pool, tie.selection, len(state.jobs))
                        # Solver feasibility tolerances are in model units; enforce the requested
                        # carbon tie tolerance independently before accepting the secondary result.
                        if math.fsum(c.carbon_kg for c in earlier) <= limit + 1e-9:
                            revised = validate_plan(state, earlier, deadline=deadline)
                            rounds += 1
                            if all(w is not None and w.finish_ns <= j.deadline_ns for w, j in zip(revised, state.jobs)):
                                verified.append((earlier, revised))
                            if revised != tuple(c.window for c in earlier):
                                reason = "queue_validation_changed_intervals"
                                pool = tuple(update_windows(state, pool, earlier, revised, costs))
                                continue
                plan = self._prefer(verified, state, costs)
                return self._decision(state, *plan, costs, attempts, phases, began, rounds, None)
        except TimeoutError:
            reason = "decision_time_limit"

        if verified:
            plan = self._prefer(verified, state, costs)
            return self._decision(state, *plan, costs, attempts, phases, began, rounds, "verified_incumbent_" + reason)
        selected, windows, complete = self._fallback(state, forecast, costs, deadline)
        if not complete:
            reason += "_origin_budget"
        return self._decision(state, selected, windows, costs, attempts, phases, began, rounds, reason)

    @staticmethod
    def _selected(pool, indices, size):
        chosen = tuple(sorted((pool[i] for i in indices), key=lambda c: c.job_index))
        if tuple(c.job_index for c in chosen) != tuple(range(size)):
            raise ValueError("Validated assignment must contain one candidate for every job")
        return chosen

    def _prefer(self, verified, state, costs):
        scored = []
        for plan, execution in verified:
            carbon = math.fsum(c.network_kg + costs.compute(state.sites[c.site_index].site_id,
                                                            state.jobs[c.job_index], window)
                               for c, window in zip(plan, execution))
            scored.append((carbon, sum(c.dispatch_tick for c in plan), plan, execution))
        limit = min(row[0] for row in scored) + self.carbon_tolerance_kg
        _, _, plan, execution = min((row for row in scored if row[0] <= limit), key=lambda row: (row[1], row[0]))
        return plan, execution

    def _fallback(self, state, forecast, costs, deadline):
        by_job = [[] for _ in state.jobs]
        known = {site.site_id: forecast.intensity(site.site_id, 0) for site in state.sites}
        if perf_counter() < deadline:
            for c in build_candidates(state, known, self.energy, self.delay_fn):
                by_job[c.job_index].append(c)
                if perf_counter() >= deadline:
                    break
            else:
                try:
                    chosen = earliest_finish(state, by_job, deadline=deadline)
                    plan = tuple(RollingCandidate(**vars(c), dispatch_tick=0) for c in chosen)
                    return plan, validate_plan(state, plan, deadline=deadline), True
                except TimeoutError:
                    pass
        # At budget exhaustion, local dispatch releases every job to the platform queue.
        origin_index = {site.site_id: i for i, site in enumerate(state.sites)}
        plan = tuple(RollingCandidate(job.index, origin_index[job.origin_id], 0, None, 0.0, 0.0, 0)
                     for job in state.jobs)
        return plan, (None,) * len(plan), False

    @staticmethod
    def _decision(state, selected, windows, costs, attempts, phases, began, rounds, reason):
        ticks = tuple(c.dispatch_tick for c in selected)
        sites = tuple(c.site_index + 1 for c in selected)
        network = tuple(costs.network(state.sites[c.site_index].site_id, j, c.dispatch_tick)
                        for c, j in zip(selected, state.jobs))
        compute = tuple(costs.compute(state.sites[c.site_index].site_id, j, w)
                        for c, j, w in zip(selected, state.jobs, windows))
        return RollingDecision(
            tuple(action if tick == 0 else 0 for tick, action in zip(ticks, sites)), windows, tuple(attempts), reason,
            sum(w is None or w.finish_ns > j.deadline_ns for w, j in zip(windows, state.jobs)), perf_counter() - began,
            network, compute, rounds, ticks, sites, tuple(phases),
        )
