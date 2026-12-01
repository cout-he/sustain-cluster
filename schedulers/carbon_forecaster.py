"""Decision-time carbon estimates with optional perfect-foresight benchmarking."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from numbers import Integral
from types import MappingProxyType

import pandas as pd

from schedulers.state_snapshot import HOUR_NS, STEP_NS, HourlyCarbon


@dataclass(frozen=True)
class CarbonForecast:
    mode: str
    decision_ns: int
    _year_start_ns: int
    _observed: Mapping[int, float]
    _same_hour: Mapping[int, tuple[float, ...]]
    _oracle_at: Callable[[int, int], float] | None = None

    def intensity(self, site_id: int, tick: int) -> float:
        """Return g CO₂e/kWh for a 15-minute offset from this decision."""
        if not isinstance(tick, Integral) or tick < 0:
            raise ValueError("Carbon forecast tick must be a nonnegative integer")
        target_ns = self.decision_ns + int(tick) * STEP_NS
        target_hour = (target_ns - self._year_start_ns) // HOUR_NS
        if self._oracle_at is not None:
            return self._oracle_at(site_id, target_hour)
        decision_hour = (self.decision_ns - self._year_start_ns) // HOUR_NS
        if self.mode == "historical" and target_hour > decision_hour:
            return self._same_hour[site_id][target_hour % 24]
        return self._observed[site_id]


class CarbonForecaster:
    """Read each real hourly record only when it is available to the decision."""

    def __init__(self, data_dir, locations: dict[int, str], year: int, mode="persistence", *, history_days=1):
        if mode not in {"persistence", "historical", "oracle"}:
            raise ValueError(f"Unknown carbon forecast mode {mode!r}")
        if not isinstance(history_days, Integral) or history_days < 1:
            raise ValueError("history_days must be a positive integer")
        if not locations:
            raise ValueError("Carbon forecasting requires at least one site")
        self.mode = mode
        self._history_days = history_days
        self._data_dir = data_dir
        self._locations = dict(locations)
        self._year = year
        self._start_ns = pd.Timestamp(year=year, month=1, day=1, tz="UTC").value
        self._end_ns = pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC").value
        self._source = None

    def __enter__(self):
        if self._source is not None:
            raise RuntimeError("Carbon forecaster context is already open")
        self._prefix = {site_id: [] for site_id in self._locations}
        self._read_hours = 0
        self._last_decision_ns = self._start_ns
        self._profile_hour = -1
        self._profile = MappingProxyType({})
        self._source = HourlyCarbon(self._data_dir, self._locations, self._year).__enter__()
        return self

    def __exit__(self, *error):
        try:
            return self._source.__exit__(*error)
        finally:
            self._source = None

    def _read_through(self, hour: int):
        if self._source is None:
            raise RuntimeError("Use the carbon forecaster within its open context")
        while self._read_hours <= hour:
            timestamp_ns = self._start_ns + self._read_hours * HOUR_NS
            if timestamp_ns >= self._end_ns:
                raise ValueError("Oracle carbon is unavailable beyond the source year")
            timestamp = pd.Timestamp(timestamp_ns, unit="ns", tz="UTC")
            for site_id, value in self._source.as_of(timestamp).items():
                self._prefix[site_id].append(value)
            self._read_hours += 1

    def _oracle_at(self, site_id: int, hour: int) -> float:
        self._read_through(hour)
        return self._prefix[site_id][hour]

    def _historical_profile(self, hour: int):
        for site_id, values in self._prefix.items():
            profile = []
            for hour_of_day in range(24):
                last_seen = hour - (hour - hour_of_day) % 24
                stop = max(-1, last_seen - 24 * self._history_days)
                indices = range(last_seen, stop, -24)
                mean = math.fsum(values[i] for i in indices) / len(indices) if indices else values[hour]
                profile.append(mean)
            yield site_id, tuple(profile)

    def as_of(self, time) -> CarbonForecast:
        timestamp = pd.Timestamp(time)
        if timestamp.tzinfo is None:
            raise ValueError("Carbon decisions require a timezone-aware timestamp")
        decision_ns = timestamp.value
        if not self._start_ns <= decision_ns < self._end_ns:
            raise ValueError("Carbon decisions must lie in the UTC source year")
        if self._source is None:
            raise RuntimeError("Use the carbon forecaster within its open context")
        if decision_ns < self._last_decision_ns:
            raise ValueError("Carbon decisions must be nondecreasing")

        hour = (decision_ns - self._start_ns) // HOUR_NS
        # The causal providers never pass execution offsets to the source. For
        # long tasks historical mode repeats this frozen UTC hour-of-day profile.
        self._read_through(hour)
        self._last_decision_ns = decision_ns
        if self.mode == "historical" and hour != self._profile_hour:
            self._profile = MappingProxyType(dict(self._historical_profile(hour)))
            self._profile_hour = hour
        observed = MappingProxyType({site_id: values[hour] for site_id, values in self._prefix.items()})
        oracle = self._oracle_at if self.mode == "oracle" else None
        return CarbonForecast(self.mode, decision_ns, self._start_ns, observed, self._profile, oracle)
