import csv

import pandas as pd
import pytest

from schedulers.carbon_forecaster import CarbonForecaster


YEAR = 2023
START = pd.Timestamp("2023-01-01T00:00:00Z")
TIMESTAMP = "Datetime (UTC)"
INTENSITY = "Carbon Intensity gCO₂eq/kWh (direct)"


def source(tmp_path, *, poison_after=None, offset=0, location="SITE"):
    file_dir = tmp_path / "carbon_intensity" / location / str(YEAR)
    file_dir.mkdir(parents=True)
    with (file_dir / f"{location}_{YEAR}_hourly.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((TIMESTAMP, INTENSITY))
        for index, time in enumerate(pd.date_range(START, periods=120, freq="h")):
            day, hour = divmod(index, 24)
            value = "future-not-readable" if poison_after is not None and time > poison_after else offset + day * 100 + hour
            writer.writerow((time.isoformat(), value))


def test_historical_keeps_the_known_hour_and_avoids_poison_future_rows(tmp_path):
    decision = pd.Timestamp("2023-01-04T04:45:00Z")
    source(tmp_path, poison_after=decision.floor("h"))
    source(tmp_path, poison_after=decision.floor("h"), offset=25, location="SECOND")

    with CarbonForecaster(tmp_path, {1: "SITE", 8: "SECOND"}, YEAR, mode="historical", history_days=3) as feed:
        forecast = feed.as_of(decision)
        assert forecast.mode == "historical"
        assert forecast.decision_ns == decision.value
        assert forecast.intensity(1, 0) == 304
        assert forecast.intensity(8, 0) == 329
        assert forecast.intensity(1, 1) == 105
        assert forecast.intensity(1, 5) == 106
        assert forecast.intensity(8, 96) == 229
        assert forecast.intensity(1, 97) == 105
        assert forecast.intensity(1, 96 * 8 + 5) == 106


def test_previous_day_prediction_switches_only_at_an_hour_boundary(tmp_path):
    source(tmp_path)
    with CarbonForecaster(tmp_path, {1: "SITE"}, YEAR, mode="historical", history_days=1) as feed:
        decision = feed.as_of(pd.Timestamp("2023-01-04T04:15:00Z"))
        assert [decision.intensity(1, tick) for tick in range(7)] == [304, 304, 304, 205, 205, 205, 205]
        new_decision = feed.as_of(pd.Timestamp("2023-01-04T05:00:00Z"))
        assert new_decision.intensity(1, 0) == 305
        assert decision.intensity(1, 3) == 205


def test_persistence_does_not_parse_future_and_history_warmup_uses_current(tmp_path):
    source(tmp_path, poison_after=START)
    for mode in ("persistence", "historical"):
        with CarbonForecaster(tmp_path, {1: "SITE"}, YEAR, mode=mode, history_days=14) as feed:
            decision = feed.as_of(START)
            assert decision.intensity(1, 100_000) == 0.0
            with pytest.raises(ValueError, match="nonnegative integer"):
                decision.intensity(1, -1)


def test_oracle_has_separate_future_access_and_accepts_out_of_order_queries(tmp_path):
    source(tmp_path)
    ending_hour = pd.Timestamp("2023-01-04T04:45:00Z")
    with CarbonForecaster(tmp_path, {1: "SITE"}, YEAR, mode="oracle") as feed:
        oracle = feed.as_of(ending_hour)
        assert oracle.mode == "oracle"
        assert oracle.intensity(1, 9) == 307
        assert oracle.intensity(1, 0) == 304
        assert oracle.intensity(1, 1) == 305
        assert feed.as_of(ending_hour + pd.Timedelta(minutes=15)).intensity(1, 0) == 305

    with CarbonForecaster(tmp_path, {1: "SITE"}, YEAR, mode="persistence") as feed:
        assert feed.as_of(ending_hour).intensity(1, 9) == 304
