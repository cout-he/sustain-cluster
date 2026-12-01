"""Select a deterministic carbon forecast from the pre-experiment July window."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schedulers.carbon_forecaster import CarbonForecaster
from utils.config_loader import load_yaml


EXPERIMENT_START = pd.Timestamp("2023-08-01T05:00:00Z")
STEP = pd.Timedelta(minutes=15)


@dataclass
class Errors:
    count: int = 0
    absolute: float = 0.0
    squared: float = 0.0

    def add(self, error):
        self.count += 1
        self.absolute += abs(error)
        self.squared += error * error

    def summary(self):
        return {
            "count": self.count,
            "mae": self.absolute / self.count if self.count else None,
            "rmse": math.sqrt(self.squared / self.count) if self.count else None,
        }


def validate(data_dir, sites, start, end, leads, history_days):
    decisions = pd.date_range(start, end - leads * STEP, freq=STEP, inclusive="left")
    models = [("persistence", 1), *(("historical", days) for days in history_days)]
    pooled = {model: Errors() for model in models}
    per_lead = {model: [Errors() for _ in range(leads)] for model in models}
    future = {model: Errors() for model in models}
    with ExitStack() as stack:
        truth = stack.enter_context(CarbonForecaster(data_dir, sites, start.year, mode="oracle"))
        providers = {
            model: stack.enter_context(CarbonForecaster(data_dir, sites, start.year, mode=mode, history_days=days))
            for model in models
            for mode, days in [model]
        }
        for decision in decisions:
            actual = truth.as_of(decision)
            predictions = {model: provider.as_of(decision) for model, provider in providers.items()}
            current_hour = decision.floor("h")
            for lead in range(1, leads + 1):
                future_hour = (decision + lead * STEP).floor("h") > current_hour
                for site_id in sites:
                    target = actual.intensity(site_id, lead)
                    for model, forecast in predictions.items():
                        error = forecast.intensity(site_id, lead) - target
                        pooled[model].add(error)
                        per_lead[model][lead - 1].add(error)
                        if future_hour:
                            future[model].add(error)

    metrics = [
        {
            "mode": mode,
            "history_days": days if mode == "historical" else None,
            "all_leads": pooled[mode, days].summary(),
            "strictly_future_hours": future[mode, days].summary(),
            "by_lead_ticks": {
                lead: errors.summary() for lead, errors in enumerate(per_lead[mode, days], 1)
            },
        }
        for mode, days in models
    ]
    ranked = sorted(metrics, key=lambda entry: (entry["all_leads"]["mae"], entry["all_leads"]["rmse"]))
    best = ranked[0]
    historical = next(entry for entry in ranked if entry["mode"] == "historical")
    return {
        "validation_begin_utc": start.isoformat(),
        "validation_end_utc_exclusive": end.isoformat(),
        "latest_target_utc": (decisions[-1] + leads * STEP).isoformat(),
        "official_experiment_begin_utc": EXPERIMENT_START.isoformat(),
        "sites": sites,
        "decisions": len(decisions),
        "lead_ticks": list(range(1, leads + 1)),
        "error_unit": "g CO2e/kWh",
        "selection_criterion": "pooled MAE, then pooled RMSE, across sites and leads",
        "selected": {"mode": best["mode"], "history_days": best["history_days"]},
        "best_historical_days": historical["history_days"],
        "models": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-07-01T00:00:00Z")
    parser.add_argument("--end", default="2023-08-01T00:00:00Z")
    parser.add_argument("--lead-ticks", type=int, default=8)
    parser.add_argument("--history-days", type=int, nargs="+", default=[1, 3, 7, 14])
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/phase2/forecast_validation.json")
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        parser.error("Provide timezone-aware validation boundaries")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if (
        args.lead_ticks < 1
        or min(args.history_days) < 1
        or start.floor("15min") != start
        or end.floor("15min") != end
        or end - start <= args.lead_ticks * STEP
        or end > EXPERIMENT_START
        or start.year != (end - STEP).year
    ):
        parser.error("Use a complete 15-minute holdout before the experiment, within one source year")
    sites = {site["dc_id"]: site["location"] for site in load_yaml(REPO_ROOT / "configs/env/datacenters.yaml")["datacenters"]}
    report = validate(REPO_ROOT / "data", sites, start, end, args.lead_ticks, list(dict.fromkeys(args.history_days)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Validated {report['decisions']} decisions. Selected {report['selected']}.")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
