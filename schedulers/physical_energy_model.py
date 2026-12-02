"""Evaluate DCcluster-Opt's current-step physical power on isolated site models."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from utils.make_envs import make_dc_env


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Power:
    it_kw: float
    hvac_kw: float
    total_kw: float


class PhysicalEnergyModel:
    """Site-local equipment models without a workload queue or simulation clock.

    The current platform step overwrites its rack, air temperature and cooling
    diagnostics from the new inputs. None of those previous values feeds the
    next step's power. Wet bulb feeds water usage only in this power path.
    """

    def __init__(self, sites):
        self._site_models = {}
        for site in sites:
            site_id = site["dc_id"]
            if site_id in self._site_models:
                raise ValueError(f"Duplicate physical model for site {site_id}")
            cores, gpus, memory = site["total_cores"], site["total_gpus"], site["total_mem"]
            # Match the original cluster's nominal sizing and physical config.
            capacity_mw = (6 * cores + 500 * gpus + 2.5 * memory) / 1e6
            model, _ = make_dc_env(
                month=site.get("month"), location=site["location"],
                dc_config_file=REPO_ROOT / site["dc_config_file"], datacenter_capacity_mw=capacity_mw,
                max_bat_cap_Mw=site.get("max_bat_cap_Mw", 2.0), use_ls_cpu_load=True,
                add_cpu_usage=False, total_cores=cores, total_gpus=gpus, dc_memory_GB=memory,
            )
            self._site_models[site_id] = model

    def power(self, site_id, cpu, gpu, memory, dry, wet, setpoint=22) -> Power:
        """Evaluate IT, recorded HVAC, and total facility kW at fractions in [0, 1]."""
        if not all(0.0 <= value <= 1.0 for value in (cpu, gpu, memory)):
            raise ValueError("CPU, GPU and memory utilization must be fractions in [0, 1]")
        if not all(isfinite(value) for value in (dry, wet, setpoint)):
            raise ValueError("Physical temperatures must be finite")
        model = self._site_models[site_id]
        model.update_workloads(cpu, memory, gpu)
        model.set_ambient_temp(dry, wet)
        _, _, _, _, info = model.step(setpoint)
        return Power(
            float(info["dc_ITE_total_power_kW"]), float(info["dc_HVAC_total_power_kW"]),
            float(info["dc_total_power_kW"]),
        )

    def delta(self, site_id, before, after, dry, wet, setpoint=22) -> Power:
        """Subtract powers at the same weather and setpoint, keeping signed deltas."""
        base = self.power(site_id, *before, dry, wet, setpoint)
        loaded = self.power(site_id, *after, dry, wet, setpoint)
        return Power(loaded.it_kw - base.it_kw, loaded.hvac_kw - base.hvac_kw, loaded.total_kw - base.total_kw)

    def thermal_parameters(self, site_id, setpoint=22) -> dict:
        """Extract the configured coefficients of the original rack and HVAC models."""
        model = self._site_models[site_id]
        config = model.DC_Config
        equipment = model.dc
        rack = equipment.racks_list[0]
        # The fan model is affine in the reference rack's mean normalized load.
        self.power(site_id, 0.0, 0.0, 0.0, 20.0, 15.0, setpoint)
        idle_airflow = float(rack.get_total_rack_fan_v())
        self.power(site_id, 1.0, 1.0, 1.0, 20.0, 15.0, setpoint)
        full_airflow = float(rack.get_total_rack_fan_v())
        rack_count = len(equipment.racks_list)
        supply = rack.clamp_supply_approach_temp(equipment.rack_supply_approach_temp_list[0])
        return_approaches = config.RACK_RETURN_APPROACH_TEMP_LIST
        return_average = sum(return_approaches) / len(return_approaches)
        return {
            "setpoint_c": setpoint,
            "flow_weights": [1 / 3] * 3 if rack.has_gpus else [0.5, 0.0, 0.5],
            "heat_load": {
                "airflow_at_idle": idle_airflow,
                "airflow_slope": full_airflow - idle_airflow,
                "approach_offset_c": supply + return_average - 14.01,
                "rack_heat_coefficient": (
                    1.918 * (1000.0 / rack_count) ** 1.096 / (config.C_AIR * config.RHO_AIR * 0.526)
                ),
                "crac_flow_coefficient": config.RHO_AIR * config.C_AIR * config.CRAC_SUPPLY_AIR_FLOW_RATE_pu,
            },
            "hvac_config": {key: float(getattr(config, key)) for key in (
                "RHO_AIR", "C_AIR", "CRAC_SUPPLY_AIR_FLOW_RATE_pu", "CRAC_FAN_REF_P",
                "CRAC_REFRENCE_AIR_FLOW_RATE_pu", "CT_FAN_REF_P", "CW_PRESSURE_DROP",
                "CW_WATER_FLOW_RATE", "CW_PUMP_EFFICIENCY", "CT_PRESSURE_DROP", "CT_WATER_FLOW_RATE",
                "CT_PUMP_EFFICIENCY", "CT_REFRENCE_AIR_FLOW_RATE",
            )},
        }
