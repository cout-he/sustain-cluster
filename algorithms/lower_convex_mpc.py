"""Rolling 16-step Cooling V3 LP-MPC controller interface and load forecaster."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


HORIZON = 16
CARBON_PRICE_USD_PER_KG = 0.10
THERMAL_SLACK_USD_PER_C = 1000.0
POWER_TOLERANCE_KW = 1e-7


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
    marginal_carbon_trajectory: np.ndarray = None
    net_carbon_trajectory: np.ndarray = None


class LowerConvexMPC:
    def __init__(self, plant, battery, thermal, *, horizon=HORIZON,
                 carbon_price=CARBON_PRICE_USD_PER_KG, thermal_penalty=THERMAL_SLACK_USD_PER_C):
        if getattr(plant, "physics_mode", None) != "cooling_v3":
            raise ValueError("LowerConvexMPC only supports physics_mode='cooling_v3'")
        self.plant = plant
        self.battery = battery
        self.thermal = thermal
        self.horizon = horizon
        self.carbon_price = carbon_price
        self.thermal_penalty = thermal_penalty
        self.rated_it_kw = plant._it_rated_w / 1000.0
        self.offsets = np.arange(horizon)
        self.recent_loads = None

    def solve(self, forecast, zone_c, energy_kwh, *, first_it_delta_kw=0.0, it_delta_kw=None):
        from algorithms.cooling_mpc import solve_cooling
        return solve_cooling(self, forecast, zone_c, energy_kwh, first_it_delta_kw, it_delta_kw)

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
