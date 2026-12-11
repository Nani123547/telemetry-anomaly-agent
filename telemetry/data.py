"""Deterministic synthetic pump telemetry; never represents live equipment."""

from functools import lru_cache

import numpy as np
import pandas as pd

SENSORS = {
    "temperature": {"unit": "°C", "mean": 65.0, "std": 1.1},
    "pressure": {"unit": "bar", "mean": 5.0, "std": 0.12},
    "vibration": {"unit": "mm/s", "mean": 2.0, "std": 0.10},
}
SAMPLES_PER_CYCLE = 120
CYCLES = ("cycle-001", "cycle-002", "cycle-003")


def make_frame(seed: int, cycles: tuple[str, ...], faults: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    count = len(cycles) * SAMPLES_PER_CYCLE
    phase = np.tile(np.linspace(0, 2 * np.pi, SAMPLES_PER_CYCLE), len(cycles))
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC"),
        "cycle": np.repeat(cycles, SAMPLES_PER_CYCLE),
    })
    for sensor, spec in SENSORS.items():
        frame[sensor] = (
            spec["mean"]
            + spec["std"] * 0.4 * np.sin(phase)
            + rng.normal(0, spec["std"], count)
        )
    frame["injected_fault"] = False
    if faults:
        for cycle, start, stop, changes in (
            ("cycle-002", 55, 59, {"pressure": -1.7}),
            ("cycle-003", 42, 49, {"temperature": 14, "vibration": 1.8}),
            ("cycle-003", 94, 97, {"pressure": -2.0}),
        ):
            indices = frame.index[frame["cycle"].eq(cycle)][start:stop]
            for sensor, offset in changes.items():
                frame.loc[indices, sensor] += offset
            frame.loc[indices, "injected_fault"] = True
    return frame


@lru_cache(maxsize=1)
def _dataset() -> pd.DataFrame:
    return make_frame(42, CYCLES, faults=True)


def dataset() -> pd.DataFrame:
    return _dataset().copy(deep=True)


def baseline() -> pd.DataFrame:
    return make_frame(123, tuple(f"baseline-{i}" for i in range(12)), faults=False)
