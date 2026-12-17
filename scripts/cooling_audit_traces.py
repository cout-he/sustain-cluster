"""Reproduce E5 and E6 without training. Run from project root."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.lower_convex_mpc import LowerConvexMPC
from scripts.eval_hrl_mpc import run_rbc_baseline
from scripts import verify_sp_accuracy
from utils.config_loader import load_yaml

OUT = ROOT / "experiment_reports/cooling_v3_audit"
CACHE = ROOT / "results/cooling_audit"


def collect():
    """Capture the exogenous 16-step inputs to enable paired comparisons."""
    config = load_yaml(ROOT / "configs/env/sim_config_paper.yaml")["simulation"]
    config["physics_mode"] = "cooling_v3"
    sites = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]
    site_map = {s["total_cores"]: s["dc_id"] for s in sites}
    assert len(site_map) == len(sites)
    original = LowerConvexMPC.solve
    samples = []

    def capture(self, fc, zone, energy, **kwargs):
        result = original(self, fc, zone, energy, **kwargs)
        p = self.plant.cooling
        site_id = site_map[p.cfg.total_cores]
        samples.append(np.r_[site_id, zone, p.state[1], energy, result.cooling_kw[0],
                             result.hvac_kw[0], result.shadow_price, fc.loads.ravel(),
                             fc.price_usd_per_kwh, fc.carbon_kg_per_kwh, fc.ambient_c, fc.wet_bulb_c])
        return result

    rows = []
    for month in (2, 5, 8, 11):
        samples.clear()
        start = f"2023-{month:02d}-15 05:00:00"
        with patch.object(LowerConvexMPC, "solve", capture):
            row = run_rbc_baseline("MPC-only", "lowest_carbon_reserved", True, config, sites,
                                   start_utc=start, duration_days=1, seed=123,
                                   carbon_price=.30, sla_penalty=10.)
        trace = np.asarray(samples)
        assert trace.shape == (480, 119)
        assert all((trace[:, 0] == i).sum() == 96 for i in site_map.values())
        np.save(CACHE / f"{month:02d}.npy", trace)
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "E6_closed_loop.csv", index=False, float_format="%.8f")
        print(start, row["MPC_HVAC_WAPE_Pct"], row["Thermal_Violation_Count"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["E5", "E6", "split", "both"], default="both")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage in ("E6", "both"):
        collect()
    if args.stage != "E6":
        extra = ["--audit-split"] if args.stage == "split" else ["--compare-affine"]
        label = "E5_split" if args.stage == "split" else "E5"
        for month in ("02", "05", "08", "11"):
            with patch.object(sys, "argv", ["verify_sp_accuracy.py", "--physics-mode", "cooling_v3",
                       "--duration-days", "1", "--sample-every-steps", "8", "--max-tasks-per-sample", "4",
                       "--start-utc", f"2023-{month}-15 05:00:00", "--output-csv", str(OUT / f"{label}_{month}.csv"), *extra]):
                verify_sp_accuracy.main()


if __name__ == "__main__":
    main()
