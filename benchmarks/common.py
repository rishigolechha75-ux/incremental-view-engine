"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import gc
import json
import platform
import statistics
import time
from pathlib import Path

import duckdb

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def environment() -> dict:
    return {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
    }


def timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def median_ms(samples: list[float]) -> float:
    return round(statistics.median(samples) * 1000, 4)


def quiet_gc() -> None:
    """Move loaded data out of the collector's sight.

    CPython's cyclic collector otherwise rescans millions of long-lived rows at
    arbitrary moments, which would show up as random latency spikes.
    """
    gc.collect()
    gc.freeze()


def save(name: str, report: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote reports/{name}.json")
