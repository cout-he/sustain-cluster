"""Causal persistence from the original Open-Meteo hourly archives."""

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import mmap
from numbers import Integral
from pathlib import Path
import re
from types import MappingProxyType

import pandas as pd


DAY_NS = 24 * 60 * 60 * 1_000_000_000
_OFFSET = re.compile(rb'"utc_offset_seconds"\s*:\s*(-?[0-9]+)\s*[,}]')
_ELEMENT = re.compile(rb'\s*(?:,\s*)?("(?:[^"\\]|\\.)*"|[^,\]\s]+|\])')


@dataclass(frozen=True)
class _Observation:
    utc_ns: int
    raw_dry_c: float

    def conditions(self) -> tuple[float, float]:
        # Match Weather_Manager.reset and _interpolate_weather_data at an
        # observed hour. The existing wet-bulb proxy is based on unclipped dry.
        dry = min(45.0, max(0.0, self.raw_dry_c))
        wet = min(45.0, max(0.0, 0.9 * self.raw_dry_c))
        return dry, wet


@dataclass(frozen=True)
class WeatherForecast:
    decision_ns: int
    _observations: Mapping[int, _Observation]

    def conditions(self, site_id: int, tick: int) -> tuple[float, float]:
        """Return persistent platform dry/wet conditions at any execution tick."""
        if not isinstance(tick, Integral) or tick < 0:
            raise ValueError("Weather forecast tick must be a nonnegative integer")
        return self._observations[site_id].conditions()

    def raw_temperature(self, site_id: int) -> float:
        """Return the exact archived dry-bulb observation before clipping."""
        return self._observations[site_id].raw_dry_c

    def observed_ns(self, site_id: int) -> int:
        return self._observations[site_id].utc_ns


class _Archive:
    """Walk the timestamp and temperature arrays with independent cursors."""

    def __init__(self, payload: mmap.mmap, path: Path):
        self.payload = payload
        self.path = path
        offset = _OFFSET.search(payload)
        if offset is None:
            raise ValueError(f"Missing UTC offset in weather archive {path}")
        self.offset_ns = int(offset[1]) * 1_000_000_000
        if abs(self.offset_ns) >= DAY_NS:
            raise ValueError(f"Invalid UTC offset in weather archive {path}")
        self.time_cursor = self._array_start(b"time")
        self.temperature_cursor = self._array_start(b"temperature_2m")
        self.latest = None
        self.next_timestamp = self._next_utc_ns()

    def _array_start(self, name: bytes) -> int:
        # The original files also have an hourly_units section. Requiring the
        # opening bracket distinguishes its scalar keys from the hourly arrays.
        opening = re.search(rb'"' + name + rb'"\s*:\s*\[', self.payload)
        if opening is None:
            raise ValueError(f"Missing weather array {name.decode()} in {self.path}")
        return opening.end()

    def _item(self, cursor: int, name: str):
        token = _ELEMENT.match(self.payload, cursor)
        if token is None:
            raise ValueError(f"Invalid {name} array in weather archive {self.path}")
        raw = token[1]
        if raw == b"]":
            return None, cursor, True
        try:
            return json.loads(raw), token.end(), False
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"Invalid {name} observation in weather archive {self.path}") from error

    def _next_utc_ns(self) -> int | None:
        value, self.time_cursor, ended = self._item(self.time_cursor, "timestamp")
        if ended:
            return None
        if not isinstance(value, str):
            raise ValueError(f"Invalid local weather timestamp in {self.path}")
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is not None:
            raise ValueError(f"Expected a naive local weather timestamp in {self.path}")
        utc_ns = timestamp.value - self.offset_ns
        if self.latest is not None and utc_ns <= self.latest.utc_ns:
            raise ValueError(f"Weather timestamps must be strictly increasing in {self.path}")
        return utc_ns

    def observe_through(self, decision_ns: int) -> _Observation | None:
        while self.next_timestamp is not None and self.next_timestamp <= decision_ns:
            value, self.temperature_cursor, ended = self._item(self.temperature_cursor, "temperature")
            if ended or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite temperature observation in {self.path}")
            self.latest = _Observation(self.next_timestamp, float(value))
            self.next_timestamp = self._next_utc_ns()
        return self.latest


class WeatherForecaster:
    """Only decode temperatures at source timestamps no later than the decision."""

    def __init__(self, data_dir, locations: dict[int, str], year: int):
        if not locations:
            raise ValueError("Weather forecasting requires at least one site")
        self.data_dir = Path(data_dir)
        self.locations = dict(locations)
        self.year = year
        self._start_ns = pd.Timestamp(year=year, month=1, day=1, tz="UTC").value
        self._end_ns = pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC").value
        self._stack = None

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Weather forecaster context is already open")
        self._stack = ExitStack()
        self._archives = {}
        self._last_decision_ns = self._start_ns
        return self

    def __exit__(self, *error):
        try:
            return self._stack.__exit__(*error)
        finally:
            self._stack = None

    def _archive(self, site_id: int, year: int):
        key = site_id, year
        if key not in self._archives:
            path = self.data_dir / "weather" / self.locations[site_id] / f"{year}.json"
            if year != self.year and not path.is_file():
                self._archives[key] = None
            else:
                stream = self._stack.enter_context(path.open("rb"))
                payload = self._stack.enter_context(mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ))
                self._archives[key] = _Archive(payload, path)
        return self._archives[key]

    def as_of(self, time) -> WeatherForecast:
        """Capture observations at a UTC decision, with no look-ahead interpolation."""
        if self._stack is None:
            raise RuntimeError("Use the weather forecaster within its open context")
        timestamp = pd.Timestamp(time)
        if timestamp.tzinfo is None:
            raise ValueError("Weather decisions require a timezone-aware timestamp")
        decision_ns = timestamp.value
        if not self._start_ns <= decision_ns < self._end_ns:
            raise ValueError("Weather decisions must lie in the UTC source year")
        if decision_ns < self._last_decision_ns:
            raise ValueError("Weather decisions must be nondecreasing")

        local_years = [self.year]
        # At a UTC year boundary real local timestamps can live in an
        # adjacent file. Never wrap to unavailable values from December.
        if decision_ns - self._start_ns < DAY_NS:
            local_years.insert(0, self.year - 1)
        if self._end_ns - decision_ns <= DAY_NS:
            local_years.append(self.year + 1)
        observations = {}
        for site_id in self.locations:
            available = []
            for year in local_years:
                archive = self._archive(site_id, year)
                if archive is not None:
                    observed = archive.observe_through(decision_ns)
                    if observed is not None:
                        available.append(observed)
            if not available:
                raise ValueError(f"No weather observation available for site {site_id} at {timestamp}")
            observations[site_id] = max(available, key=lambda observed: observed.utc_ns)
        self._last_decision_ns = decision_ns
        return WeatherForecast(decision_ns, MappingProxyType(observations))
