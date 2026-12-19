"""Check d(shadow price)/d(carbon price) against the LP's net carbon sensitivity.

Use the stored training windows only. The battery inventory term is part of
the economic objective, not metered emissions. No optimization model is fitted.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.carbon_diagnostic import (REPORT, STEPS, V3_TRAIN_WINDOWS_UTC, configs,
                                       make_controller, read_trace, solve_snapshot)

EPS = (1e-5, 1e-6)


def derivative(mpc, row, eps):
    price = mpc.carbon_price
    zero = np.zeros(mpc.horizon)
    try:
        mpc.carbon_price = price + eps
        high = solve_snapshot(mpc, row, zero).shadow_price_trajectory
        mpc.carbon_price = price - eps
        low = solve_snapshot(mpc, row, zero).shadow_price_trajectory
        return (high-low)/(2*eps)
    finally:
        mpc.carbon_price = price


def main():
    records = []
    controllers = {k: make_controller(c, "pwl10") for k, c in configs().items()}
    for i, window in enumerate(V3_TRAIN_WINDOWS_UTC):
        tapes, _, meta = read_trace(i)
        for site, mpc in controllers.items():
            if mpc.carbon_price != meta["price"]:
                raise ValueError("Price differs from the archived LP")
            for step in STEPS:
                row = tapes[site][step-1]
                base = solve_snapshot(mpc, row, marginal=True)
                net, physical = base.net_carbon_trajectory, base.marginal_carbon_trajectory
                if net is None or physical is None:
                    raise ValueError(f"Unidentified basis at {window}, {site}, {step}")
                for eps in EPS:
                    fd = derivative(mpc, row, eps)
                    if not np.isfinite([net, physical, fd]).all():
                        raise ValueError("Nonfinite sensitivity")
                    gap = np.abs(fd-net)
                    records.append(dict(window=window, site=site, decision_step=step,
                                        price=mpc.carbon_price, epsilon=eps, slots=len(fd),
                                        mean_abs_error=gap.mean(), max_abs_error=gap.max(),
                                        errors_over_1e_5=int((gap > 1e-5).sum()),
                                        inventory_affected_slots=int((np.abs(net-physical)>1e-5).sum())))
    out = pd.DataFrame(records)
    out.to_csv(REPORT/"shadow_carbon_link.csv", index=False, float_format="%.12g")
    print(out.groupby("epsilon").agg({"slots":"sum", "mean_abs_error":"mean",
                                      "max_abs_error":"max", "errors_over_1e_5":"sum",
                                      "inventory_affected_slots":"sum"}).to_string())


if __name__ == "__main__":
    main()
