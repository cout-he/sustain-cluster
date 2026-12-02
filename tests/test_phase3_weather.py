import json

import pandas as pd
import pytest

from schedulers.weather_forecaster import WeatherForecaster


def write_weather(root, location, year, offset, temperatures, *, times=None, poison=False):
    path = root / "weather" / location / f"{year}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if times is None:
        times = [f"{year}-01-01T{index:02}:00" for index in range(len(temperatures))]
    archive = {
        "timezone": "America/Los_Angeles",
        "utc_offset_seconds": offset,
        "hourly_units": {"time": "iso8601", "temperature_2m": "°C"},
        "hourly": {"time": times, "temperature_2m": temperatures},
    }
    payload = json.dumps(archive, ensure_ascii=False, indent=2)
    if poison:
        payload = payload.replace('"future-poison"', "future-poison")
    path.write_text(payload, encoding="utf-8")


def test_forecast_uses_archive_offset_and_keeps_future_values_unparsed(tmp_path):
    write_weather(tmp_path, "WEST", 2023, -7 * 3600, [20, "future-poison"], poison=True)
    write_weather(tmp_path, "EAST", 2023, 11 * 3600, [18], times=["2023-01-01T18:00"])
    decision_time = pd.Timestamp("2023-01-01T07:45:00Z")
    with WeatherForecaster(tmp_path, {4: "WEST", 7: "EAST"}, 2023) as reader:
        decision = reader.as_of(decision_time)
        assert decision.decision_ns == decision_time.value
        assert decision.observed_ns(4) == pd.Timestamp("2023-01-01T07:00:00Z").value
        assert decision.observed_ns(7) == decision.observed_ns(4)
        assert decision.conditions(4, 0) == (20, 18)
        assert decision.conditions(7, 8) == pytest.approx((18, 16.2))
        assert decision.conditions(4, 5000) == (20, 18)
        with pytest.raises(ValueError, match="temperature"):
            reader.as_of(pd.Timestamp("2023-01-01T08:00:00Z"))


def test_weather_matches_platform_projection_and_preserves_snapshot(tmp_path):
    write_weather(tmp_path, "SITE", 2023, 0, [52, -6, 18])
    with WeatherForecaster(tmp_path, {1: "SITE"}, 2023) as reader:
        first = reader.as_of(pd.Timestamp("2023-01-01T00:30:00Z"))
        second = reader.as_of(pd.Timestamp("2023-01-01T01:00:00Z"))
        assert first.raw_temperature(1) == 52
        assert first.conditions(1, 1) == (45, 45)
        assert second.raw_temperature(1) == -6
        assert second.conditions(1, 20) == (0, 0)
        with pytest.raises(ValueError, match="nonnegative integer"):
            first.conditions(1, -1)


def test_utc_new_year_uses_previous_local_year_without_wrapping(tmp_path):
    write_weather(tmp_path, "WEST", 2022, -7 * 3600, [8], times=["2022-12-31T23:00"])
    write_weather(tmp_path, "WEST", 2023, -7 * 3600, [20])
    with WeatherForecaster(tmp_path, {1: "WEST"}, 2023) as reader:
        first = reader.as_of(pd.Timestamp("2023-01-01T06:45:00Z"))
        assert first.conditions(1, 0) == pytest.approx((8, 7.2))
        assert first.observed_ns(1) == pd.Timestamp("2023-01-01T06:00:00Z").value
        assert reader.as_of(pd.Timestamp("2023-01-01T07:00:00Z")).conditions(1, 0) == (20, 18)


def test_utc_year_end_can_use_the_next_local_year_after_observation(tmp_path):
    write_weather(tmp_path, "EAST", 2023, 11 * 3600, [19], times=["2023-12-31T23:00"])
    write_weather(tmp_path, "EAST", 2024, 11 * 3600, [27])
    with WeatherForecaster(tmp_path, {1: "EAST"}, 2023) as reader:
        first = reader.as_of(pd.Timestamp("2023-12-31T12:45:00Z"))
        assert first.conditions(1, 0) == pytest.approx((19, 17.1))
        assert first.conditions(1, 8) == pytest.approx((19, 17.1))
        second = reader.as_of(pd.Timestamp("2023-12-31T13:00:00Z"))
        assert second.conditions(1, 0) == pytest.approx((27, 24.3))
