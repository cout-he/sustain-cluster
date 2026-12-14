"""Continuous BESS and zone thermal state used by the calibrated MPC plant."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ThermalModel:
    alpha: float = 0.60
    approach_c: float = 2.0
    load_rise_c: float = 6.0
    initial_c: float = 22.0
    maximum_c: float = 27.0
    margin_c: float = 0.5

    def advance(self, temperature_c, setpoint_c, it_kw, rated_it_kw):
        equilibrium_c = setpoint_c + self.approach_c + self.load_rise_c * it_kw / rated_it_kw
        return self.alpha * temperature_c + (1.0 - self.alpha) * equilibrium_c


@dataclass(frozen=True)
class BatteryFlow:
    charge_kw: float
    discharge_kw: float
    grid_kw: float
    degradation_usd: float


class ContinuousBattery:
    timestep_h = 0.25
    charge_efficiency = 0.95
    discharge_efficiency = 0.95
    min_soc = 0.10
    max_soc = 0.90
    initial_soc = 0.50
    degradation_usd_per_kwh = 0.025

    def __init__(self, rated_it_kw: float):
        if not isfinite(rated_it_kw) or rated_it_kw <= 0:
            raise ValueError("Rated IT power must be positive and finite")
        self.capacity_kwh = 2.0 * rated_it_kw
        self.power_limit_kw = 0.5 * self.capacity_kwh
        self.min_energy_kwh = self.min_soc * self.capacity_kwh
        self.max_energy_kwh = self.max_soc * self.capacity_kwh
        self.reset()

    @property
    def soc(self):
        return self.energy_kwh / self.capacity_kwh

    def reset(self):
        self.energy_kwh = self.initial_soc * self.capacity_kwh

    def step(self, charge_kw, discharge_kw, facility_kw):
        if any(not isfinite(p) or p < 0 for p in (charge_kw, discharge_kw, facility_kw)):
            raise ValueError("Battery and facility powers must be nonnegative and finite")
        if charge_kw > 0 and discharge_kw > 0:
            raise ValueError("Battery cannot charge and discharge simultaneously")

        dt = self.timestep_h
        charge_kw = min(charge_kw, self.power_limit_kw,
                        (self.max_energy_kwh - self.energy_kwh) / (self.charge_efficiency * dt))
        discharge_kw = min(discharge_kw, self.power_limit_kw, facility_kw,
                           (self.energy_kwh - self.min_energy_kwh) * self.discharge_efficiency / dt)
        next_energy = self.energy_kwh + (self.charge_efficiency * charge_kw -
                                         discharge_kw / self.discharge_efficiency) * dt
        self.energy_kwh = min(self.max_energy_kwh, max(self.min_energy_kwh, next_energy))
        grid_kw = max(0.0, facility_kw + charge_kw - discharge_kw)
        wear_usd = self.degradation_usd_per_kwh * (charge_kw + discharge_kw) * dt
        return BatteryFlow(charge_kw, discharge_kw, grid_kw, wear_usd)
