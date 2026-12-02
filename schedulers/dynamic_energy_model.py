"""Frozen resource-power curves shared by offline validation and rolling MILP."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from envs.sustaindc.datacenter_model import calculate_HVAC_power
from schedulers.physical_energy_model import Power


HEAT_POWER_EXPONENT = 1.096
AIRFLOW_EXPONENT = 0.824


@dataclass(frozen=True)
class HeatLoad:
    """Exact CRAC heat load in kW as a function of IT kW and the fan-load index."""

    airflow_at_idle: float
    airflow_slope: float
    approach_offset_c: float
    rack_heat_coefficient: float
    crac_flow_coefficient: float

    def value_and_gradient(self, it_kw, flow_index):
        airflow = self.airflow_at_idle + self.airflow_slope * flow_index
        outlet_gain = self.rack_heat_coefficient * it_kw ** HEAT_POWER_EXPONENT / airflow ** AIRFLOW_EXPONENT
        lift = self.approach_offset_c + outlet_gain
        if lift <= 0.0:
            return 0.0, 0.0, 0.0
        return (
            self.crac_flow_coefficient * it_kw * lift,
            self.crac_flow_coefficient * (lift + HEAT_POWER_EXPONENT * outlet_gain),
            -self.crac_flow_coefficient * it_kw * AIRFLOW_EXPONENT * outlet_gain * self.airflow_slope / airflow,
        )

    def tangent_domain(self, it_idle, it_peak):
        # Uniform bounds for the value and gradient components on the load box.
        flow_index = 0.0 if self.airflow_slope >= 0.0 else 1.0
        peak, d_it, d_flow = self.value_and_gradient(it_peak, flow_index)
        variation = d_it * (it_peak - it_idle) + abs(d_flow)
        return -(variation + 1.0), peak, peak + variation + 1.0


class SiteEnergyModel:
    def __init__(self, row):
        self.it_base_kw = float(row["it_base_kw"])
        self.it_curves = tuple((tuple(knots), tuple(kw)) for knots, kw in row["it_curves"])
        self.fixed_pue = float(row["fixed_pue"])
        self.linear_slopes_kw = tuple(row["linear_slopes_kw"])
        self.linear_it_slopes_kw = tuple(row["linear_it_slopes_kw"])
        self.heat = HeatLoad(**row["thermal"]["heat_load"])
        self.flow_weights = tuple(row["thermal"]["flow_weights"])
        self.setpoint = float(row["thermal"]["setpoint_c"])
        self._hvac = SimpleNamespace(**row["thermal"]["hvac_config"])
        self._hvac_knots_kw = tuple(row["hvac_heat_knots_kw"])

    def it_power(self, load):
        return self.it_base_kw + sum(
            float(np.interp(value, knots, kw))
            for value, (knots, kw) in zip(load, self.it_curves, strict=True)
        )

    def flow_index(self, load):
        return sum(value * weight for value, weight in zip(load, self.flow_weights, strict=True))

    def heat_proxy(self, background):
        it_kw = self.it_power(background)
        return (it_kw, *self.heat.value_and_gradient(it_kw, self.flow_index(background)))

    def hvac_power_at_heat(self, heat_kw, dry):
        heat_kw = max(0.0, heat_kw)
        coeff = self.heat.crac_flow_coefficient
        equipment = calculate_HVAC_power(self.setpoint, self.setpoint + heat_kw / coeff, dry, 1000.0, self._hvac)
        return float((equipment[1] + equipment[3]) / 1000.0)

    @lru_cache(maxsize=4096)
    def hvac_curve(self, dry):
        """Return the signed-heat-domain adjacent knots and their sampled HVAC kW."""
        return self._hvac_knots_kw, tuple(self.hvac_power_at_heat(q, dry) for q in self._hvac_knots_kw)

    def _interpolated_hvac(self, heat_kw, dry):
        knots, kw = self.hvac_curve(dry)
        if not knots[0] - 1e-8 <= heat_kw <= knots[-1] + 1e-8:
            raise ValueError(f"Predicted CRAC heat {heat_kw} kW falls outside frozen bounds")
        return float(np.interp(heat_kw, knots, kw))

    def power(self, load, dry, mode):
        """Evaluate an absolute load point for the validation metrics."""
        mode = mode.lower()
        if mode in ("l", "linear"):
            idle_heat = self.heat.value_and_gradient(self.it_base_kw, 0.0)[0]
            idle_hvac = self._interpolated_hvac(idle_heat, dry)
            it_kw = self.it_base_kw + sum(x * a for x, a in zip(load, self.linear_it_slopes_kw, strict=True))
            total_kw = self.it_base_kw + idle_hvac + sum(x * a for x, a in zip(load, self.linear_slopes_kw, strict=True))
            return Power(it_kw, total_kw - it_kw, total_kw)
        it_kw = self.it_power(load)
        if mode in ("n", "it"):
            hvac_kw = (self.fixed_pue - 1) * it_kw
        elif mode in ("d", "dynamic"):
            heat_kw = self.heat.value_and_gradient(it_kw, self.flow_index(load))[0]
            hvac_kw = self._interpolated_hvac(heat_kw, dry)
        else:
            raise ValueError(f"Unknown energy approximation {mode!r}")
        return Power(it_kw, hvac_kw, it_kw + hvac_kw)

    def delta(self, before, after, dry, mode):
        """Evaluate a signed aggregate increment exactly as represented in the MILP."""
        mode = mode.lower()
        if mode in ("l", "linear"):
            difference = [a - b for a, b in zip(after, before, strict=True)]
            it_kw = sum(x * a for x, a in zip(difference, self.linear_it_slopes_kw, strict=True))
            total_kw = sum(x * a for x, a in zip(difference, self.linear_slopes_kw, strict=True))
            return Power(it_kw, total_kw - it_kw, total_kw)
        it_before, heat_before, grad_it, grad_flow = self.heat_proxy(before)
        it_kw = self.it_power(after) - it_before
        if mode in ("n", "it"):
            hvac_kw = (self.fixed_pue - 1) * it_kw
        elif mode in ("d", "dynamic"):
            heat_after = heat_before + grad_it * it_kw + grad_flow * (self.flow_index(after) - self.flow_index(before))
            hvac_kw = self._interpolated_hvac(heat_after, dry) - self._interpolated_hvac(heat_before, dry)
        else:
            raise ValueError(f"Unknown energy approximation {mode!r}")
        return Power(it_kw, hvac_kw, it_kw + hvac_kw)


class DynamicEnergyModel:
    def __init__(self, calibration):
        self.sites = {int(row["site_id"]): SiteEnergyModel(row) for row in calibration["sites"]}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
