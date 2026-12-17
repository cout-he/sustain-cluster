"""Rolling 16-step physical LP and first-step KKT workload sensitivity."""

from dataclasses import dataclass
import threading
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeResult, OptimizeWarning, linprog
from scipy.sparse import csr_matrix, vstack

try:
    import scipy.optimize._highspy._core as _highs_core
except Exception:  # pragma: no cover - fallback for non-standard SciPy builds
    _highs_core = None

_HIGHS_TLS = threading.local()


SETPOINTS = np.array([18.0, 20.0, 22.0, 24.0, 26.5])
HORIZON = 16
CARBON_PRICE_USD_PER_KG = 0.10
THERMAL_SLACK_USD_PER_C = 1000.0
POWER_TOLERANCE_KW = 1e-7
GRID, CHARGE, DISCHARGE, ZONE, ENERGY, SLACK, FIRST_ANCHOR = range(7)
FLOW, STAGE_COST, PROJECTED_SLACK, SETPOINT = range(4)
ANCHOR_PAIRS = np.array([(left, right) for left in range(len(SETPOINTS))
                         for right in range(left + 1, len(SETPOINTS))])


@dataclass(frozen=True)
class MPCForecast:
    loads: np.ndarray  # CPU, memory and GPU fractions in that order
    price_usd_per_kwh: np.ndarray
    carbon_kg_per_kwh: np.ndarray
    ambient_c: np.ndarray
    wet_bulb_c: np.ndarray
    reference_setpoint_c: float


@dataclass(frozen=True)
class MPCSolution:
    setpoint_c: np.ndarray
    grid_kw: np.ndarray
    charge_kw: np.ndarray
    discharge_kw: np.ndarray
    zone_c: np.ndarray
    energy_kwh: np.ndarray
    thermal_slack_c: np.ndarray
    objective_usd: float
    power_dual_usd_per_kwh: float
    thermal_limit_dual: float
    thermal_sensitivity: float
    marginal_pue: float
    shadow_price: float
    shadow_price_trajectory: np.ndarray = None
    power_dual_trajectory: np.ndarray = None
    thermal_sensitivity_trajectory: np.ndarray = None
    marginal_pue_trajectory: np.ndarray = None
    cooling_kw: np.ndarray = None  # gross coil kW thermal, cooling_v3 only
    hvac_kw: np.ndarray = None
    server_mass_c: np.ndarray = None


class LowerConvexMPC:
    def __init__(self, plant, battery, thermal, *, horizon=HORIZON,
                 carbon_price=CARBON_PRICE_USD_PER_KG, thermal_penalty=THERMAL_SLACK_USD_PER_C):
        self.plant = plant
        self.battery = battery
        self.thermal = thermal
        self.horizon = horizon
        self.carbon_price = carbon_price
        self.thermal_penalty = thermal_penalty
        self.rated_it_kw = plant._it_rated_w / 1000.0
        self.offsets = np.arange(horizon)
        self.recent_loads = None
        if getattr(plant, "physics_mode", None) != "cooling_v3":
            self._build_lp_structure()
            self._build_projected_structure()

    def _build_lp_structure(self):
        h = self.horizon
        width = FIRST_ANCHOR + len(SETPOINTS)
        idx = np.arange(h * width).reshape(h, width)
        eq = np.zeros((3 * h, h * width))
        ub = np.zeros((2 * h, h * width))
        dt = self.battery.timestep_h
        a = self.thermal.alpha

        for t, row in enumerate(idx):
            eq[t, row[FIRST_ANCHOR:]] = 1.0
            eq[h + t, row[ZONE]] = 1.0
            eq[h + t, row[FIRST_ANCHOR:]] = -(1.0 - a) * SETPOINTS
            eq[2 * h + t, row[ENERGY]] = 1.0
            eq[2 * h + t, row[CHARGE]] = -self.battery.charge_efficiency * dt
            eq[2 * h + t, row[DISCHARGE]] = dt / self.battery.discharge_efficiency
            if t:
                eq[h + t, idx[t - 1, ZONE]] = -a
                eq[2 * h + t, idx[t - 1, ENERGY]] = -1.0

            # Leave slots in CSR for the five time-varying power coefficients.
            ub[t, row[[GRID, CHARGE, DISCHARGE]]] = [-1.0, 1.0, -1.0]
            ub[t, row[FIRST_ANCHOR:]] = 1.0
            ub[h + t, row[[ZONE, SLACK]]] = [1.0, -1.0]

        self.eq = csr_matrix(eq)
        self.ub = csr_matrix(ub)
        self.idx = idx
        self.power_data_idx = self.ub.indptr[:h, None] + 3 + np.arange(len(SETPOINTS))
        row_bounds = [
            (0.0, None), (0.0, self.battery.power_limit_kw), (0.0, self.battery.power_limit_kw),
            (None, None), (self.battery.min_energy_kwh, self.battery.max_energy_kwh), (0.0, None),
            *[(0.0, None)] * len(SETPOINTS),
        ]
        self.bounds = row_bounds * h
        self.rhs_ub = np.r_[np.zeros(h), np.full(h, self.thermal.maximum_c - self.thermal.margin_c)]
        self.objective = np.zeros(idx.shape)
        self.objective[:, [CHARGE, DISCHARGE]] = self.battery.degradation_usd_per_kwh * dt
        self.objective[:, SLACK] = self.thermal_penalty

    def _build_projected_structure(self):
        h = self.horizon
        idx = np.arange(h * (SETPOINT + 1)).reshape(h, SETPOINT + 1)
        limits = np.zeros((4 * h, idx.size))
        dt = self.battery.timestep_h
        # Condense the RC recurrence exactly: T = A * b + (1-alpha) * A * T_set.
        offsets = self.offsets[:, None] - self.offsets
        self.thermal_propagation = np.tril(self.thermal.alpha ** np.maximum(offsets, 0))
        self.heat_control = (1.0 - self.thermal.alpha) * self.thermal_propagation
        for t, row in enumerate(idx):
            limits[t, idx[:t + 1, SETPOINT]] = self.heat_control[t, :t + 1]
            limits[t, row[PROJECTED_SLACK]] = -1.0
            limits[h + t, idx[:t + 1, FLOW]] = dt
            limits[3 * h + t, row[STAGE_COST]] = -1.0
            # Coefficient for wear when net grid power is zero is set at solve time.
            limits[3 * h + t, row[FLOW]] = 1.0
        limits[2 * h:3 * h] = -limits[h:2 * h]

        self.projected_limits = csr_matrix(limits)
        self.projected_idx = idx
        cap = self.battery.power_limit_kw
        eta_c, eta_d = self.battery.charge_efficiency, self.battery.discharge_efficiency
        self.projected_bounds = [(-cap / eta_d, cap * eta_c), (0.0, None),
                                 (0.0, None), (SETPOINTS[0], SETPOINTS[-1])] * h
        self.projected_objective = np.zeros(idx.shape)
        self.projected_objective[:, PROJECTED_SLACK] = self.thermal_penalty
        self.power_columns = idx[:, [FLOW, STAGE_COST, SETPOINT]]
        left, right = ANCHOR_PAIRS.T
        self.pair_spans = SETPOINTS[right] - SETPOINTS[left]
        self.pair_offsets = SETPOINTS - SETPOINTS[left, None]
        self.interior_anchors = (SETPOINTS > SETPOINTS[left, None]) & (SETPOINTS < SETPOINTS[right, None])
        self.projected_rows = None

        # Smaller exact LP when independent minimum-power setpoints already
        # meet every thermal constraint. State of charge stays a coupled problem.
        battery_idx = np.arange(2 * h).reshape(h, 2)
        battery_rows = np.zeros((3 * h, 2 * h))
        for offset in range(3):
            battery_rows[offset * h + self.offsets, battery_idx[:, FLOW]] = 1.0
            battery_rows[offset * h + self.offsets, battery_idx[:, STAGE_COST]] = -1.0
        storage_rows = limits[h:3 * h, idx[:, [FLOW, STAGE_COST]].ravel()]
        self.battery_ub = csr_matrix(np.vstack((battery_rows, storage_rows)))
        self.battery_bounds = self.projected_bounds[:2] * h

    def _solve_projected(self, anchor_kw, effective, rhs_eq, anchor_sensitivity, heat_coeff):
        """Project the five-weight simplex onto the lower power envelope.

        At positive import prices, an optimal solution exists on this envelope.
        The grid lower bound covers the zero-import corner. Each supporting
        line yields cost constraints with transferable power duals.
        """
        h = self.horizon
        dt = self.battery.timestep_h
        initial_kwh = rhs_eq[2 * h]
        heat_base = self.thermal_propagation @ rhs_eq[h:2 * h]
        best = np.argmin(anchor_kw, axis=1)
        free_setpoints = SETPOINTS[best]
        free_zone = heat_base + self.heat_control @ free_setpoints
        if np.all(free_zone < self.rhs_ub[h:] - 1e-7):
            # Stage cost is nondecreasing in facility draw at positive prices.
            # The unconstrained per-step power minima are therefore globally optimal
            # when their complete RC trajectory already meets the safety limits.
            best_vals = anchor_kw[self.offsets, best][:, None]
            ties = np.abs(anchor_kw - best_vals) <= 1e-9
            m_pue_traj = np.where(ties, anchor_sensitivity, np.inf).min(axis=1)
            return self._solve_battery_only(
                anchor_kw[self.offsets, best], effective, initial_kwh, free_setpoints,
                free_zone, m_pue_traj,
            )

        left, right = ANCHOR_PAIRS.T
        slopes = (anchor_kw[:, right] - anchor_kw[:, left]) / self.pair_spans
        # A chord is a lower-envelope facet if every anchor is on or above it.
        relative_kw = anchor_kw[:, None, :] - anchor_kw[:, left, None]
        residual_kw = slopes[:, :, None] * self.pair_offsets - relative_kw
        supporting = (residual_kw <= 1e-9).all(axis=2)
        # Keep consecutive anchors on collinear faces for local power sensitivities.
        supporting &= ~((np.abs(residual_kw) <= 1e-9) & self.interior_anchors).any(axis=2)
        layout = supporting.tobytes()
        if self.projected_rows is None or layout != self.projected_rows[0]:
            steps, facets = np.nonzero(supporting)
            both_steps = np.tile(steps, 2)
            data = np.tile([1.0, -1.0, 1.0], len(both_steps))
            power_rows = csr_matrix((data, self.power_columns[both_steps].ravel(),
                                     np.arange(0, 3 * (len(both_steps) + 1), 3)),
                                    shape=(len(both_steps), self.projected_idx.size))
            ub_template = vstack((power_rows, self.projected_limits), format="csr")
            self.projected_rows = layout, steps, facets, ub_template
        _, steps, facets, ub_template = self.projected_rows
        facet_slopes = slopes[steps, facets]
        intercepts = anchor_kw[steps, left[facets]] - facet_slopes * SETPOINTS[left[facets]]
        n_facets = len(steps)
        ub = ub_template.copy()
        slope_qty = slice(2, 6 * n_facets, 3)
        ub.data[slope_qty] = np.tile(facet_slopes, 2)

        eta_c, eta_d = self.battery.charge_efficiency, self.battery.discharge_efficiency
        wear_ratio = self.battery.degradation_usd_per_kwh / effective
        # With positive prices, simultaneous flow strictly increases operating cost.
        # Express stage cost / effective price as the maximum of the charging,
        # discharging and zero-grid branches, using signed stored power as input.
        ub.data[:3 * n_facets:3] = ((1.0 + wear_ratio) / eta_c)[steps]
        ub.data[3 * n_facets:6 * n_facets:3] = ((1.0 - wear_ratio) * eta_d)[steps]
        ub.data[-2 * h::2] = -wear_ratio * eta_d

        rhs_ub = np.r_[-intercepts, -intercepts, self.rhs_ub[h:] - heat_base,
                       np.full(h, self.battery.max_energy_kwh - initial_kwh),
                       np.full(h, initial_kwh - self.battery.min_energy_kwh), np.zeros(h)]
        terminal_price = effective.mean() * eta_d
        objective = self.projected_objective.copy()
        objective[:, STAGE_COST] = effective * dt
        objective[:, FLOW] = -terminal_price * dt
        result = self._solve_cost_epigraph(objective, ub, rhs_ub, self.projected_bounds)

        trajectory = result.x.reshape(self.projected_idx.shape)
        temperatures = trajectory[:, SETPOINT]

        # Full 16-step analytical KKT marginal power & thermal dual trajectories
        k0_all, k1_all = left[facets], right[facets]
        frac_all = (temperatures[steps] - SETPOINTS[k0_all]) / self.pair_spans[facets]
        m_pue_all_facets = (
            (1.0 - frac_all) * anchor_sensitivity[steps, k0_all]
            + frac_all * anchor_sensitivity[steps, k1_all]
        )
        facet_power_duals = -(
            result.ineqlin.marginals[:n_facets]
            + result.ineqlin.marginals[n_facets:2 * n_facets]
        ) / dt
        power_dual_traj = np.bincount(steps, weights=facet_power_duals, minlength=h).astype(np.float64)
        power_sens_traj = np.bincount(
            steps, weights=facet_power_duals * m_pue_all_facets, minlength=h,
        ).astype(np.float64)
        m_pue_traj = np.empty(h, dtype=np.float64)
        pos_dual = np.abs(power_dual_traj) > 1e-12
        m_pue_traj[pos_dual] = power_sens_traj[pos_dual] / power_dual_traj[pos_dual]
        for s_idx in np.flatnonzero(~pos_dual):
            m_pue_traj[s_idx] = float(np.interp(temperatures[s_idx], SETPOINTS, anchor_sensitivity[s_idx]))

        heat_duals = -result.ineqlin.marginals[2 * n_facets:2 * n_facets + h]
        thermal_limit_dual = float(heat_duals[0])
        # KKT back-substitution recovers the equality RHS dual vector dJ*/db_k for all k=0..H-1.
        thermal_sens_traj = (heat_duals @ self.thermal_propagation).astype(np.float64)
        sp_traj = power_sens_traj + thermal_sens_traj * (heat_coeff / dt)

        power_dual = float(power_dual_traj[0])
        m_pue = float(m_pue_traj[0])
        thermal_sensitivity = float(thermal_sens_traj[0])
        signed_flow = trajectory[:, FLOW]
        charge = np.maximum(signed_flow, 0.0) / eta_c
        discharge = np.maximum(-signed_flow, 0.0) * eta_d
        energy_kwh = initial_kwh + dt * np.cumsum(signed_flow)
        facility_kw = np.full(h, -np.inf)
        np.maximum.at(facility_kw, steps, facet_slopes * temperatures[steps] + intercepts)
        grid_kw = np.maximum(0.0, facility_kw + charge - discharge)
        return MPCSolution(
            temperatures, grid_kw, charge, discharge, heat_base + self.heat_control @ temperatures, energy_kwh,
            trajectory[:, PROJECTED_SLACK], float(result.fun - terminal_price * initial_kwh),
            power_dual, thermal_limit_dual, thermal_sensitivity, m_pue,
            float(sp_traj[0]), sp_traj, power_dual_traj, thermal_sens_traj, m_pue_traj,
        )

    @staticmethod
    def _solve_cost_epigraph(objective, ub, rhs_ub, bounds):
        # Reuse a persistent thread-local HiGHS instance (primal simplex) to avoid wrapper overhead.
        if _highs_core is not None:
            solver = getattr(_HIGHS_TLS, "solver", None)
            if solver is None:
                solver = _highs_core._Highs()
                opts = _highs_core.HighsOptions()
                opts.presolve = "off"
                opts.simplex_strategy = 4
                opts.output_flag = False
                opts.log_to_console = False
                opts.highs_debug_level = int(_highs_core.HighsDebugLevel.kHighsDebugLevelNone)
                solver.passOptions(opts)
                _HIGHS_TLS.solver = solver
                _HIGHS_TLS.bounds_cache = {}
                _HIGHS_TLS.lhs_cache = {}

            bounds_key = (len(bounds), tuple(bounds))
            cached_bounds = _HIGHS_TLS.bounds_cache.get(bounds_key)
            if cached_bounds is None:
                inf = _highs_core.kHighsInf
                lb = np.array([-inf if b[0] is None else float(b[0]) for b in bounds], dtype=np.float64)
                ub_v = np.array([inf if b[1] is None else float(b[1]) for b in bounds], dtype=np.float64)
                cached_bounds = (lb, ub_v)
                _HIGHS_TLS.bounds_cache[bounds_key] = cached_bounds
            lb, ub_v = cached_bounds

            m_rows = int(rhs_ub.shape[0])
            lhs = _HIGHS_TLS.lhs_cache.get(m_rows)
            if lhs is None:
                lhs = np.full(m_rows, -_highs_core.kHighsInf, dtype=np.float64)
                _HIGHS_TLS.lhs_cache[m_rows] = lhs

            A = ub if ub.format == "csc" else ub.tocsc()
            n_cols = int(lb.shape[0])
            lp = _highs_core.HighsLp()
            lp.num_col_ = n_cols
            lp.num_row_ = m_rows
            lp.a_matrix_.num_col_ = n_cols
            lp.a_matrix_.num_row_ = m_rows
            lp.a_matrix_.format_ = _highs_core.MatrixFormat.kColwise
            lp.col_cost_ = np.ascontiguousarray(objective.ravel(), dtype=np.float64)
            lp.col_lower_ = lb
            lp.col_upper_ = ub_v
            lp.row_lower_ = lhs
            lp.row_upper_ = np.ascontiguousarray(rhs_ub, dtype=np.float64)
            lp.a_matrix_.start_ = A.indptr
            lp.a_matrix_.index_ = A.indices
            lp.a_matrix_.value_ = A.data

            solver.clearSolver()
            solver.passModel(lp)
            solver.run()
            model_status = solver.getModelStatus()
            if model_status != _highs_core.HighsModelStatus.kOptimal:
                raise RuntimeError(
                    f"Lower MPC failed (HiGHS {int(model_status)}): {solver.modelStatusToString(model_status)}"
                )
            sol = solver.getSolution()
            info = solver.getInfo()
            return OptimizeResult(
                x=np.asarray(sol.col_value, dtype=np.float64),
                fun=float(info.objective_function_value),
                ineqlin=OptimizeResult(marginals=np.asarray(sol.row_dual, dtype=np.float64)),
            )

        # SciPy forwards HiGHS's native primal-simplex option.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Unrecognized options detected.*simplex_strategy", OptimizeWarning)
            result = linprog(objective.ravel(), A_ub=ub, b_ub=rhs_ub, bounds=bounds,
                             method="highs", options={"presolve": False, "simplex_strategy": 4})
        if not result.success:
            raise RuntimeError(f"Lower MPC failed (HiGHS {result.status}): {result.message}")
        return result

    def _solve_battery_only(self, facility_kw, effective, initial_kwh, setpoints, zone, m_pue_traj):
        h = self.horizon
        dt = self.battery.timestep_h
        eta_c, eta_d = self.battery.charge_efficiency, self.battery.discharge_efficiency
        wear_ratio = self.battery.degradation_usd_per_kwh / effective
        terminal_price = effective.mean() * eta_d
        objective = np.column_stack((np.full(h, -terminal_price * dt), effective * dt))
        ub = self.battery_ub.copy()
        ub.data[:6 * h:2] = np.r_[(1.0 + wear_ratio) / eta_c, (1.0 - wear_ratio) * eta_d, -wear_ratio * eta_d]
        rhs_ub = np.r_[-facility_kw, -facility_kw, np.zeros(h),
                       np.full(h, self.battery.max_energy_kwh - initial_kwh),
                       np.full(h, initial_kwh - self.battery.min_energy_kwh)]
        result = self._solve_cost_epigraph(objective, ub, rhs_ub, self.battery_bounds)
        stored_kw = result.x[::2]
        charge = np.maximum(stored_kw, 0.0) / eta_c
        discharge = np.maximum(-stored_kw, 0.0) * eta_d
        grid_kw = np.maximum(0.0, facility_kw + charge - discharge)
        energy_kwh = initial_kwh + dt * np.cumsum(stored_kw)
        power_dual_traj = (-(result.ineqlin.marginals[:h] + result.ineqlin.marginals[h:2 * h]) / dt).astype(np.float64)
        thermal_sens_traj = np.zeros(h, dtype=np.float64)
        m_pue_arr = np.asarray(m_pue_traj, dtype=np.float64)
        if m_pue_arr.ndim == 0:
            m_pue_arr = np.full(h, float(m_pue_arr), dtype=np.float64)
        sp_traj = power_dual_traj * m_pue_arr
        power_dual = float(power_dual_traj[0])
        marginal_pue = float(m_pue_arr[0])
        return MPCSolution(
            setpoints, grid_kw, charge, discharge, zone, energy_kwh, np.zeros(h),
            float(result.fun - terminal_price * initial_kwh), power_dual, 0.0, 0.0,
            marginal_pue, float(sp_traj[0]), sp_traj, power_dual_traj, thermal_sens_traj, m_pue_arr,
        )

    def solve(self, forecast, zone_c, energy_kwh, *, first_it_delta_kw=0.0, it_delta_kw=None):
        if getattr(self.plant, "physics_mode", None) == "cooling_v3":
            from algorithms.cooling_mpc import solve_cooling
            return solve_cooling(self, forecast, zone_c, energy_kwh, first_it_delta_kw, it_delta_kw)
        h = self.horizon
        dt = self.battery.timestep_h
        t = self.thermal
        effective = forecast.price_usd_per_kwh + self.carbon_price * forecast.carbon_kg_per_kwh
        cpu, mem, gpu = forecast.loads.T[:, :, None]
        setpoints = np.r_[SETPOINTS, forecast.reference_setpoint_c]
        ambient, wet_bulb = forecast.ambient_c[:, None], forecast.wet_bulb_c[:, None]
        total_kw, it_kw = self.plant.sample_calibrated_power_kw(
            cpu, mem, gpu, setpoints, ambient, wet_bulb,
        )

        delta_vec = np.zeros(h, dtype=np.float64)
        if first_it_delta_kw:
            delta_vec[0] += float(first_it_delta_kw)
        if it_delta_kw is not None:
            delta_vec += np.asarray(it_delta_kw, dtype=np.float64)

        if np.any(delta_vec != 0.0):
            anchors_kw = self.plant.calibrated_total_power_kw(
                it_kw[:, :-1] + delta_vec[:, None], SETPOINTS, ambient, wet_bulb,
            )
            forecast_it_kw = it_kw[:, -1] + delta_vec
        else:
            anchors_kw = total_kw[:, :-1].copy()
            forecast_it_kw = it_kw[:, -1].copy()

        heat_coeff = (1.0 - t.alpha) * t.load_rise_c / self.rated_it_kw
        rhs_eq = np.r_[np.ones(h), (1.0 - t.alpha) * t.approach_c + heat_coeff * forecast_it_kw,
                       np.zeros(h)]
        rhs_eq[h] += t.alpha * zone_c
        rhs_eq[2 * h] = energy_kwh

        # Vectorized marginal facility draw at every anchor across all H horizon steps.
        epsilon = 0.01  # kW
        perturbed_anchors = self.plant.calibrated_total_power_kw(
            it_kw[:, :-1] + (delta_vec[:, None] + epsilon), SETPOINTS, ambient, wet_bulb,
        )
        anchor_sensitivity = (perturbed_anchors - anchors_kw) / epsilon
        if np.all(effective > 0):
            return self._solve_projected(
                anchors_kw, effective, rhs_eq, anchor_sensitivity, heat_coeff,
            )

        return self._solve_simplex(anchors_kw, effective, rhs_eq, anchor_sensitivity, heat_coeff)

    def _solve_simplex(self, anchors_kw, effective, rhs_eq, anchor_sensitivity, heat_coeff):
        h = self.horizon
        dt = self.battery.timestep_h
        objective = self.objective.copy()
        objective[:, GRID] = effective * dt
        objective[-1, ENERGY] = -effective.mean() * self.battery.discharge_efficiency

        ub = self.ub.copy()
        ub.data[self.power_data_idx] = anchors_kw
        # At nonpositive prices, close the power balance on both sides to prevent fictitious imports.
        exact_grid_steps = np.flatnonzero(effective <= 0)
        eq = self.eq
        if exact_grid_steps.size:
            eq = vstack((eq, ub[exact_grid_steps]), format="csr")
            rhs_eq = np.r_[rhs_eq, np.zeros(exact_grid_steps.size)]

        def optimize(bounds):
            result = linprog(objective.ravel(), A_ub=ub, b_ub=self.rhs_ub,
                             A_eq=eq, b_eq=rhs_eq, bounds=bounds, method="highs")
            if not result.success:
                raise RuntimeError(f"Lower MPC failed (HiGHS {result.status}): {result.message}")
            return result

        result = optimize(self.bounds)
        trajectory = result.x.reshape(self.idx.shape)
        simultaneous = (trajectory[:, CHARGE] > POWER_TOLERANCE_KW) & (
            trajectory[:, DISCHARGE] > POWER_TOLERANCE_KW
        )
        if simultaneous.any():
            # Extreme negative tariffs can reward battery losses. Fix conflicting directions
            # according to net stored-energy flow and re-solve the resulting feasible LP.
            direction_bounds = self.bounds.copy()
            while simultaneous.any():
                for step in np.flatnonzero(simultaneous):
                    charging = self.battery.charge_efficiency * trajectory[step, CHARGE]
                    discharging = trajectory[step, DISCHARGE] / self.battery.discharge_efficiency
                    disabled = DISCHARGE if charging >= discharging else CHARGE
                    direction_bounds[self.idx[step, disabled]] = (0.0, 0.0)
                result = optimize(direction_bounds)
                trajectory = result.x.reshape(self.idx.shape)
                simultaneous = (trajectory[:, CHARGE] > POWER_TOLERANCE_KW) & (
                    trajectory[:, DISCHARGE] > POWER_TOLERANCE_KW
                )

        weights = trajectory[:, FIRST_ANCHOR:]
        m_pue_traj = np.einsum("tk,tk->t", weights, anchor_sensitivity).astype(np.float64)
        power_dual_traj = (-result.ineqlin.marginals[:h] / dt).astype(np.float64)
        if exact_grid_steps.size:
            power_dual_traj[exact_grid_steps] -= result.eqlin.marginals[3 * h:] / dt
        thermal_limit_dual = -float(result.ineqlin.marginals[h])
        # The equality is written T_next - a*T_prev - (1-a)*T_set = b.
        # HiGHS gives dJ/db directly for equality RHSs, including later thermal limits.
        thermal_sens_traj = result.eqlin.marginals[h:2 * h].astype(np.float64, copy=True)
        sp_traj = power_dual_traj * m_pue_traj + thermal_sens_traj * (heat_coeff / dt)

        marginal_pue = float(m_pue_traj[0])
        power_dual = float(power_dual_traj[0])
        thermal_sensitivity = float(thermal_sens_traj[0])
        shadow_price = float(sp_traj[0])

        return MPCSolution(
            weights @ SETPOINTS, trajectory[:, GRID], trajectory[:, CHARGE], trajectory[:, DISCHARGE],
            trajectory[:, ZONE], trajectory[:, ENERGY], trajectory[:, SLACK], float(result.fun),
            power_dual, thermal_limit_dual, thermal_sensitivity, marginal_pue, shadow_price,
            sp_traj, power_dual_traj, thermal_sens_traj, m_pue_traj,
        )

    def forecast(self, site):
        """Use known task completions and recent utilization to predict future IT loads."""
        plant = self.plant
        current = np.array([plant.cpu_load_frac, plant.mem_load_frac, plant.gpu_load_frac])
        if self.recent_loads is None:
            self.recent_loads = current.copy()
        else:
            self.recent_loads = 0.20 * current + 0.80 * self.recent_loads

        loads = np.zeros((self.horizon, 3))
        if site.running_tasks:
            ends, cores, memory, gpus = zip(*(
                (task.finish_time.value, task.cores_req, task.mem_req, task.gpu_req)
                for task in site.running_tasks
            ))
            step_ns = 900_000_000_000  # 15 minutes
            remaining_ns = np.asarray(ends, dtype=np.int64) - site.current_time_task.value
            first_inactive = np.clip((remaining_ns + step_ns - 1) // step_ns, 0, self.horizon)
            capacities = (site.total_cores, site.total_mem_GB, site.total_gpus)
            for column, (used, capacity) in enumerate(zip((cores, memory, gpus), capacities)):
                if capacity > 0:
                    departures = np.bincount(first_inactive, weights=used, minlength=self.horizon + 1)
                    loads[:, column] = (departures.sum() - np.cumsum(departures[:-1])) / capacity

        ema_weight = -np.expm1(-self.offsets[:, None] / 4.0)
        loads += ema_weight * np.maximum(0.0, self.recent_loads - loads)
        loads = np.clip(loads, 0.0, 1.0)
        loads[0] = current

        price, ci, weather = site.price_manager, site.ci_manager, site.weather_manager

        def window(values, start):
            return values[(start + self.offsets) % len(values)]

        return MPCForecast(
            loads, window(price.prices, price.index) / 1000.0,
            window(ci.carbon_smooth, ci.time_step) / 1000.0,
            window(weather.temperature_data, weather.time_step),
            window(weather.wet_bulb_data, weather.time_step), site.current_crac_setpoint,
        )

    def control(self, site):
        start = perf_counter()
        forecast = self.forecast(site)
        solve_start = perf_counter()
        solution = self.solve(forecast, site.zone_temperature_c, self.battery.energy_kwh)
        end = perf_counter()
        return solution, (end - start) * 1000.0, (end - solve_start) * 1000.0
