"""Timing utilities for clearcut."""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class TimingRecord:
    """Record of a single timed operation."""
    name: str
    elapsed_ms: float
    metadata: dict = field(default_factory=dict)


class Timer:
    """Simple context-manager timer."""

    def __init__(self, name: str = "operation"):
        self.name = name
        self.start: float | None = None
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        if self.start is not None:
            self.elapsed_ms = (time.perf_counter() - self.start) * 1000


@contextmanager
def timed(name: str = "operation"):
    """Context manager that yields elapsed_ms."""
    timer = Timer(name)
    try:
        yield timer
    finally:
        timer.__exit__(None, None, None)


def aggregate_timings(records: list[TimingRecord]) -> dict[str, dict]:
    """Aggregate timing records by name."""
    from collections import defaultdict
    import statistics

    grouped: dict[str, list[float]] = defaultdict(list)
    for r in records:
        grouped[r.name].append(r.elapsed_ms)

    result = {}
    for name, times in grouped.items():
        result[name] = {
            "count": len(times),
            "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times),
            "p95_ms": sorted(times)[int(len(times) * 0.95)] if len(times) > 1 else times[0],
            "min_ms": min(times),
            "max_ms": max(times),
        }
    return result
