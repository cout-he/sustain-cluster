"""Site-scale thermal model. Units are kW, kWh, hours and degrees Celsius.

Equipment coefficients: EnergyPlus datasets/Chillers.idf, ElectricEIRChiller
York YT 1023kW/5.81COP/Vanes. Scaling and all site assumptions are scenarios.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class CoolingParameters:
    capacity_ratio: float = 1.25
    heat_capacity_per_kw: float = 0.04
    air_share: float = 0.20
    server_rise_k: float = 4.0
    area_per_rack: float = 4.5
    hotspot_k: float = 1.0
    ups: float = 0.94
    pdu: float = 0.98
    tower_approach_k: float = 3.0
    exchanger_approach_k: float = 2.0
    water_rise_k: float = 6.0
    tower_fraction: float = 0.02
    pump_fraction: float = 0.015
    crah_fraction: float = 0.025
    economizer: bool = True
    segments: int = 10

    def __post_init__(self):
        if not (0 < self.air_share < 1 and 0 < self.ups <= 1 and 0 < self.pdu <= 1
                and 0 <= self.hotspot_k < 8 and self.segments >= 1
                and min(self.heat_capacity_per_kw, self.server_rise_k, self.area_per_rack,
                        self.capacity_ratio, self.water_rise_k) > 0
                and min(self.tower_fraction, self.pump_fraction, self.crah_fraction,
                        self.tower_approach_k, self.exchanger_approach_k) >= 0):
            raise ValueError("Invalid cooling parameters")


class CoolingPlant:
    dt = 0.25
    supply_c = 6.67
    min_plr = 0.09
    ref_cop = 5.81

    def __init__(self, config, params=CoolingParameters()):
        self.cfg = config
        self.p = params
        self.rated = float(self.it_kw(np.ones(3), 22.0))
        self.nominal = self.rated * params.capacity_ratio
        self.electric_factor = 1 / (params.ups * params.pdu)
        self.crah_kw = self.rated * params.crah_fraction
        self.cap = self.rated * params.heat_capacity_per_kw * np.array(
            [params.air_share, 1 - params.air_share])
        self.ua = config.NUM_RACKS * params.area_per_rack / (200 * 4.16)
        self.us = self.rated / params.server_rise_k
        # ZOH for [air, server mass, IT, net cooling, ambient]. The CRAH
        # motor is indoors. Other conversion and pump losses are outside.
        m = np.zeros((5, 5))
        m[0] = np.array([-self.ua - self.us, self.us, 0, -1, self.ua]) / self.cap[0]
        m[1] = np.array([self.us, -self.us, 1, 0, 0]) / self.cap[1]
        self.transition = expm(m * self.dt)[:2]
        self.minute_air = np.stack([expm(m * minute / 60)[0] for minute in range(1, 16)])
        self.reset()

    def reset(self, initial_c=22.0):
        self.state = np.array([initial_c, initial_c], dtype=float)

    def components(self, loads, inlet):
        """CPU, server fans, DRAM, GPU kW. Uniform utilization, exact device counts."""
        c = self.cfg
        cpu, _, gpu = np.moveaxis(np.asarray(loads), -1, 0)
        lo, hi = c.INLET_TEMP_RANGE
        theta = np.clip((np.asarray(inlet) - lo) / (hi - lo), 0, 1)
        def interpolate(low, high):
            return ((1 - cpu) * (low[0] + theta * (high[0] - low[0]))
                    + cpu * (low[1] + theta * (high[1] - low[1])))
        peak, idle = c.DEFAULT_SERVER_POWER_CHARACTERISTICS[0]
        cpu_w = np.maximum(idle, peak * interpolate(c.CPU_POWER_RATIO_LB, c.CPU_POWER_RATIO_UB))
        # Variable server fans, with a minimum airflow for idle hardware.
        speed = np.maximum(0.3, interpolate(c.IT_FAN_AIRFLOW_RATIO_LB, c.IT_FAN_AIRFLOW_RATIO_UB))
        if c.total_gpus:
            speed = np.maximum(speed, 0.3 + 0.7 * gpu)
        fan_w = c.ITFAN_REF_P * (speed / c.ITFAN_REF_V_RATIO) ** 3
        idle_gpu, peak_gpu = c.NVIDIA_V100
        gpu_w = c.total_gpus * (idle_gpu + (peak_gpu - idle_gpu) * np.log2(1 + gpu))
        return (cpu_w * c.total_servers / 1000, fan_w * c.total_servers / 1000,
                0.00007 * c.total_mem_GB, gpu_w / 1000)

    def it_kw(self, loads, inlet):
        return sum(self.components(loads, inlet))

    def equipment(self, wet):
        """Scaled mechanical capacity, full-power factor and WSE share."""
        p, x = self.p, self.supply_c
        tower_out = np.asarray(wet) + p.tower_approach_k
        if not np.all(np.isfinite(tower_out)) or np.any(tower_out > 35):
            raise ValueError("Condenser inlet exceeds York curve domain or is not finite")
        y = np.maximum(tower_out, 12.78)  # condenser bypass in cold conditions
        cap = self.nominal * (0.2571195 - 0.01571421*x - 0.003041761*x*x
                              + 0.08106512*y - 0.002568598*y*y + 0.004247073*x*y)
        eir = (0.5254964 - 0.01972389*x + 0.0003441072*x*x + 0.01651466*y
               + 0.0002005198*y*y - 0.0003193246*x*y) / self.ref_cop
        wse = np.clip((x + p.water_rise_k - tower_out - p.exchanger_approach_k)
                      / p.water_rise_k, 0, 1) * p.economizer
        return cap, eir, wse

    def limit(self, equipment):
        cap, _, wse = equipment
        return np.minimum(self.nominal, cap / np.maximum(1 - wse, 1e-12))

    def power(self, q, equipment, *, cycling=True):
        """Gross coil heat removal -> total HVAC, compressor, tower, rejection (kW)."""
        cap, eir, wse = equipment
        plr = q * (1 - wse) / cap
        r = np.maximum(plr, self.min_plr) if cycling else plr
        duty = np.minimum(1, plr / self.min_plr) if cycling else (wse < 1)
        comp = cap * eir * (0.2368399 + 0.3286421*r + 0.4344939*r*r) * duty
        reject = q + comp
        tower = self.p.tower_fraction * self.nominal * (reject / (self.nominal * (1 + 1/self.ref_cop)))**3
        return comp + tower + self.p.pump_fraction*q + self.crah_kw, comp, tower, reject

    def step(self, loads, dry, wet, target, q=None, *, extra_it_kw=0.):
        """Execute gross cooling or track the baseline's next-air target at capacity."""
        eq = self.equipment(wet)
        it = float(self.it_kw(loads, self.state[0])) + extra_it_kw
        free = self.transition @ np.r_[self.state, it, -self.crah_kw, dry]
        if q is None:
            q = (target - free[0]) / self.transition[0, 3]
        q = float(np.clip(q, 0, self.limit(eq)))
        samples = self.minute_air @ np.r_[self.state, it, q - self.crah_kw, dry]
        self.state = free + self.transition[:, 3] * q
        hvac, comp, tower, reject = self.power(q, eq)
        loss = (self.electric_factor - 1) * it
        return dict(dc_ITE_total_power_kW=it, dc_HVAC_total_power_kW=hvac,
                    dc_power_loss_kW=loss, dc_total_power_kW=it + hvac + loss,
                    dc_CT_total_power_kW=tower, dc_Compressor_total_power_kW=comp,
                    dc_CW_pump_power_kW=q*self.p.pump_fraction, dc_CT_pump_power_kW=0.,
                    dc_cooling_kWth=q, dc_wse_kWth=q*eq[2], dc_reject_kWth=reject,
                    dc_cooling_limit_kWth=float(self.limit(eq)), dc_zone_temperature_c=self.state[0],
                    dc_min_inlet_c=samples.min(), dc_max_inlet_c=samples.max(),
                    dc_server_mass_c=self.state[1], dc_hotspot_proxy_c=self.state[0]+self.p.hotspot_k,
                    dc_int_temperature=self.state[0], dc_crac_setpoint=target,
                    dc_exterior_ambient_temp=dry, dc_cpu_workload_fraction=loads[0],
                    dc_gpu_workload_fraction=loads[2], dc_mem_workload_fraction=loads[1],
                    # Evaporation equivalent only, in litres (latent heat 2450 kJ/kg).
                    dc_water_usage=reject*self.dt*3600/2450)
