"""Use aggregate site utilization when valuing deterministic rolling plans."""

from bisect import bisect_right
from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from schedulers.candidate_builder import constraint_rows
from schedulers.mixed_milp_solver import solve_mixed
from schedulers.piecewise_energy_model import Affine, PiecewiseProgram, points_in_range, sum_affine
from schedulers.resource_calendar import simulate_site
from schedulers.rolling_candidate_builder import CarbonCosts, build_rolling_candidates, update_windows, validate_plan
from schedulers.rolling_scheduler import RollingScheduler


class FacilityLinear:
    def __init__(self, model, sites):
        self.model = model
        self.capacity = {d['dc_id']: (d['total_cores'], d['total_gpus'], d['total_mem']) for d in sites}

    def compute_kwh(self, site_id, demand, occupied_steps):
        model = self.model.sites[site_id]
        return 0.25 * occupied_steps * math.fsum(
            slope * amount / capacity for slope, amount, capacity in zip(model.linear_slopes_kw, demand, self.capacity[site_id])
        )


def intervals(state, candidates, background):
    """At each occupancy event, keep the unchanged spans under one aggregate constraint."""
    columns_by_site = [[] for _ in state.sites]
    for column, candidate in enumerate(candidates):
        if candidate.window is not None:
            columns_by_site[candidate.site_index].append((column, candidate))
    for site_idx, columns in enumerate(columns_by_site):
        if not columns:
            continue
        calendar = background[site_idx].availability
        ticks = [t for t, _ in calendar]
        events = {tick: ([], []) for tick in ticks}
        for column, candidate in columns:
            events.setdefault(candidate.window.start_tick, ([], []))[0].append(column)
            events.setdefault(candidate.window.release_tick, ([], []))[1].append(column)
        edges = sorted(events)
        active = {}
        for t, end in zip(edges, edges[1:]):
            into, out = events[t]
            for i in out:
                del active[i]
            for i in into:
                active[i] = candidates[i].job_index
            if active:
                available = calendar[bisect_right(ticks, t) - 1][1]
                yield site_idx, t, end, available, tuple(active.items())


def background_utilization(capacity, free):
    return tuple(min(1.0, max(0.0, 1.0 - remaining / cap)) for cap, remaining in zip(capacity, free))


def normalized_demands(state, site, active):
    return {job: tuple(amount / cap for amount, cap in zip(state.jobs[job].demand, site.capacity))
            for job in dict.fromkeys(job for _, job in active)}


def interval_carbon(site_id, begin, end, forecast):
    return 0.25 * math.fsum(forecast.intensity(site_id, tick) for tick in range(begin, end)) / 1000


def power_expression(program, model, load, background, upper, dry, mode):
    components = [program.curve(expr, knots, values, lo, hi)
                  for expr, (knots, values), lo, hi in zip(load, model.it_curves, background, upper)]
    baseline_components = [float(np.interp(u, knots, values)) for u, (knots, values) in zip(background, model.it_curves)]
    added_it = sum_affine(components, -sum(baseline_components))
    if mode == "N":
        return added_it.scale(model.fixed_pue)

    _, heat, slope_it, slope_fan = model.heat_proxy(background)
    fan_delta = sum_affine((expr.scale(weight) for expr, weight in zip(load, model.flow_weights)),
                           -math.fsum(u * weight for u, weight in zip(background, model.flow_weights)))
    projected = added_it.scale(slope_it) + fan_delta.scale(slope_fan) + Affine({}, heat)
    # A separable interval bound keeps only HVAC knots reachable by the candidate box.
    lower = limit = heat
    for (knots, values), lo, hi, baseline, weight in zip(model.it_curves, background, upper,
                                                        baseline_components, model.flow_weights):
        support = points_in_range(knots, lo, hi)
        contributions = [slope_it * (v - baseline) + slope_fan * weight * (u - lo)
                         for u, v in zip(support, np.interp(support, knots, values))]
        lower += min(contributions)
        limit += max(contributions)
    heat_knots, hvac = model.hvac_curve(dry)
    added_hvac = program.curve(projected, heat_knots, hvac, lower, limit)
    return added_it + added_hvac + Affine({}, -float(np.interp(heat, heat_knots, hvac)))


def build_program(state, pool, background, forecast, weather, models, mode, deadline):
    program = PiecewiseProgram(len(pool), constraint_rows(state, pool, background))
    total = Affine({i: c.network_kg for i, c in enumerate(pool) if c.network_kg != 0})
    for idx, begin, end, free, active in intervals(state, pool, background):
        if perf_counter() >= deadline:
            raise TimeoutError("Dynamic objective reached the decision budget")
        site = state.sites[idx]
        weight = interval_carbon(site.site_id, begin, end, forecast)
        if not weight:
            continue
        base = background_utilization(site.capacity, free)
        demand = normalized_demands(state, site, active)
        load = tuple(Affine({col: demand[job][r] for col, job in active if demand[job][r] > 0}, base[r]) for r in range(3))
        upper = tuple(min(1, base[r] + math.fsum(u[r] for u in demand.values())) for r in range(3))
        dry, _ = weather.conditions(site.site_id, begin)
        power = power_expression(program, models.sites[site.site_id], load, base, upper, dry, mode)
        for col, coefficient in power.terms.items():
            total.terms[col] = total.terms.get(col, 0) + weight * coefficient
        total = Affine(total.terms, total.constant + weight * power.constant)
    return program, total


def evaluate_joint_plan(state, selected, windows, background, forecast, weather, models, mode):
    # Rebuild spans from the validated windows. Allocation below is diagnostic only.
    verified = tuple(replace(c, window=w) for c, w in zip(selected, windows))
    compute = [0.0] * len(verified)
    for idx, begin, end, free, active in intervals(state, verified, background):
        site = state.sites[idx]
        base = background_utilization(site.capacity, free)
        demand = normalized_demands(state, site, active)
        after = tuple(min(1.0, base[r] + math.fsum(u[r] for u in demand.values())) for r in range(3))
        dry, _ = weather.conditions(site.site_id, begin)
        added = models.sites[site.site_id].delta(base, after, dry, mode).total_kw
        carbon = added * interval_carbon(site.site_id, begin, end, forecast)
        # Prorate aggregate carbon only for the per-task output ledger.
        shares = [math.fsum(demand[job]) for _, job in active]
        denom = math.fsum(shares)
        if denom:
            for (col, _), share in zip(active, shares):
                compute[col] += carbon * share / denom
    return tuple(compute)


@dataclass(frozen=True)
class _Plan:
    selected: tuple
    windows: tuple
    attributed_compute: tuple

    @property
    def carbon(self):
        return math.fsum(self.attributed_compute) + math.fsum(c.network_kg for c in self.selected)

    @property
    def wait(self):
        return sum(c.dispatch_tick for c in self.selected)


class DynamicRollingScheduler(RollingScheduler):
    def __init__(self, energy, models, weather_source, mode, **options):
        super().__init__(energy, **options)
        if mode not in {"N", "D"}:
            raise ValueError("Dynamic rolling model must be N or D")
        self.models, self.weather_source, self.mode = models, weather_source, mode

    def decide(self, state, forecast, horizon_steps):
        if not state.jobs:
            return super().decide(state, forecast, horizon_steps)
        began = perf_counter()
        deadline = began + self.time_limit_s
        weather = self.weather_source(state.now_ns)
        costs = CarbonCosts(self.energy, forecast)
        background = tuple(simulate_site(site, (), state.now_ns) for site in state.sites)
        attempts, phases, verified = [], [], []
        rounds = 0
        reason = "no_sla_candidate"
        backend = self.backend

        def solve(program, objective, phase, n_choices):
            nonlocal backend
            while True:
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    raise TimeoutError("No budget left for dynamic solve")
                result = solve_mixed(program.vector(objective), program.rows, program.variables, n_choices=n_choices,
                                     backend=backend, time_limit_s=remaining,
                                     mip_rel_gap=self.mip_rel_gap if phase == "carbon" else 0)
                attempts.append(result)
                phases.append(phase)
                if result.status not in ("unavailable", "error") or not self.fallback_backend or backend == self.fallback_backend:
                    return result
                backend = self.fallback_backend

        def validate(result, pool):
            nonlocal rounds
            selected = self._selected(pool, result.selection, len(state.jobs))
            windows = validate_plan(state, selected, deadline=deadline)
            rounds += 1
            if all(w is not None and w.finish_ns <= j.deadline_ns for w, j in zip(windows, state.jobs)):
                attributed = evaluate_joint_plan(state, selected, windows, background, forecast, weather, self.models, self.mode)
                verified.append(_Plan(selected, windows, attributed))
            return selected, windows

        try:
            pool = tuple(build_rolling_candidates(state, forecast, self.energy, horizon_steps, self.delay_fn,
                                                  costs=costs, deadline=deadline))
            for _ in range(self.max_refinements + 1):
                if len({c.job_index for c in pool}) != len(state.jobs):
                    break
                program, objective = build_program(state, pool, background, forecast, weather,
                                                   self.models, self.mode, deadline)
                primary = solve(program, objective, "carbon", len(pool))
                if primary.selection is None:
                    reason = "solver_" + primary.status
                    break
                chosen, windows = validate(primary, pool)
                if windows != tuple(c.window for c in chosen):
                    reason = "queue_validation_changed_intervals"
                    pool = tuple(update_windows(state, pool, chosen, windows, costs))
                    continue
                if primary.status == "optimal" and any(c.dispatch_tick for c in chosen):
                    program.constrain(Affine(objective.terms), -math.inf, primary.objective + self.carbon_tolerance_kg)
                    secondary = solve(program, Affine({i: c.dispatch_tick for i, c in enumerate(pool)}), "earlier", len(pool))
                    if secondary.selection is not None:
                        prior = len(verified)
                        selected, windows = validate(secondary, pool)
                        if len(verified) > prior and verified[-1].carbon > primary.objective + objective.constant + self.carbon_tolerance_kg + 1e-8:
                            verified.pop()
                        if windows != tuple(c.window for c in selected):
                            reason = "queue_validation_changed_intervals"
                            pool = tuple(update_windows(state, pool, selected, windows, costs))
                            continue
                reason = None
                break
        except TimeoutError:
            reason = "decision_time_limit"

        if verified:
            limit = min(plan.carbon for plan in verified) + self.carbon_tolerance_kg
            plan = min((p for p in verified if p.carbon <= limit), key=lambda p: (p.wait, p.carbon))
            reason = "verified_incumbent_" + reason if reason else None
        else:
            selected, windows, complete = self._fallback(state, forecast, costs, deadline)
            if not complete:
                reason += "_origin_budget"
            plan = _Plan(selected, windows, evaluate_joint_plan(state, selected, windows, background, forecast,
                                                              weather, self.models, self.mode))
        decision = self._decision(state, plan.selected, plan.windows, costs, attempts, phases, began, rounds, reason)
        return replace(decision, predicted_compute_carbon_kg=plan.attributed_compute)
