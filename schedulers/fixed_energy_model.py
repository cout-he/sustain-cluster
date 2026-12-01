"""Read the offline fixed IT coefficients and PUE for immediate scheduling."""

import json
import math
from pathlib import Path


class FixedEnergyModel:
    def __init__(self, site_parameters):
        self._site_parameters = site_parameters

    @classmethod
    def load(cls, path):
        artifact = json.loads(Path(path).read_text(encoding="utf-8"))
        parameters = {}
        for site in artifact["sites"]:
            site_id = int(site["site_id"])
            coefficients = tuple(float(value) for value in site["it_coefficients_kw_per_unit"])
            pue = float(site["fixed_pue"])
            if len(coefficients) != 3 or any(not math.isfinite(value) or value < 0 for value in coefficients):
                raise ValueError(f"Invalid fixed IT coefficients for site {site_id}")
            if not math.isfinite(pue) or pue < 1:
                raise ValueError(f"Invalid fixed PUE for site {site_id}")
            if site_id in parameters:
                raise ValueError(f"Duplicate calibration for site {site_id}")
            parameters[site_id] = (coefficients, pue)
        if not parameters:
            raise ValueError("The calibration must contain at least one site")
        return cls(parameters)

    def compute_kwh(self, site_id: int, demand: tuple[float, float, float], occupied_steps: int) -> float:
        """Estimate task-attributable facility kWh in 15-minute occupied slots."""
        coefficients, pue = self._site_parameters[site_id]
        it_kw = sum(coefficient * amount for coefficient, amount in zip(coefficients, demand, strict=True))
        return pue * it_kw * (occupied_steps * 0.25)
