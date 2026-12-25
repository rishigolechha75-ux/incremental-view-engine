"""OpenFlights airports and routes, downloaded on first use.

Source: https://github.com/jpatokal/openflights (Open Database License 1.0).
The files are cached in data/ and never committed.
"""

from __future__ import annotations

import csv
import time
import urllib.request
from pathlib import Path

from .database import Database

URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/{}.dat"
CACHE = Path(__file__).resolve().parents[2] / "data" / "openflights"

DDL = """
CREATE TABLE airport (code VARCHAR PRIMARY KEY, name VARCHAR, city VARCHAR, country VARCHAR,
                      lat DOUBLE, lon DOUBLE);
CREATE TABLE route (airline VARCHAR NOT NULL, src VARCHAR NOT NULL, dst VARCHAR NOT NULL);
"""


def _download(url: str, attempts: int = 4) -> bytes:
    """Fetch a file, retrying with growing pauses when the network fails."""
    for n in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return r.read()
        except OSError:  # includes URLError, HTTP errors and timeouts
            if n == attempts - 1:
                raise
            time.sleep(2**n)
    raise AssertionError("unreachable")


def _read(name: str) -> list[list[str]]:
    path = CACHE / f"{name}.dat"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_download(URL.format(name)))
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def rows() -> tuple[list[tuple], list[tuple]]:
    """Airports that appear in some route, and routes between known airports."""
    airports = {
        r[4]: (r[4], r[1], r[2], r[3], float(r[6]), float(r[7]))
        for r in _read("airports") if len(r[4]) == 3
    }  # fmt: skip
    routes = sorted({
        (r[0], r[2], r[4]) for r in _read("routes")
        if r[2] in airports and r[4] in airports and r[2] != r[4]
    })  # fmt: skip
    used = {c for _, s, d in routes for c in (s, d)}
    return [a for c, a in sorted(airports.items()) if c in used], routes


def load() -> Database:
    db = Database()
    db.execute(DDL)
    airports, routes = rows()
    with db.transaction() as tx:
        tx.insert("airport", airports)
        tx.insert("route", routes)
    return db
