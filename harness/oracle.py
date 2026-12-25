"""Compares maintained views with DuckDB recomputing the same query from scratch."""

from __future__ import annotations

import math
from decimal import Decimal

import duckdb

from ivm import Database


def _order(v):
    if v is None:
        return (0, 0)
    if isinstance(v, bool | int | float | Decimal):
        # Rounding keeps rows aligned when two floats differ in the last bits.
        return (1, float(f"{float(v):.9g}"))
    return (2, str(v))


def canonical(rows) -> list[tuple]:
    return sorted(map(tuple, rows), key=lambda r: tuple(map(_order, r)))


def same_value(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def same_rows(a, b) -> bool:
    a, b = canonical(a), canonical(b)
    return len(a) == len(b) and all(
        len(x) == len(y) and all(map(same_value, x, y)) for x, y in zip(a, b, strict=True)
    )


class Mirror:
    """An engine database and a DuckDB connection that receive the same transactions."""

    def __init__(self, ddl: str):
        self.db = Database()
        self.db.execute(ddl)
        self.duck = duckdb.connect()
        self.duck.execute("SET threads = 1")
        self.duck.execute(ddl)

    def execute(self, sql: str) -> None:
        self.db.execute(sql)
        self.duck.execute(sql)

    def expected(self, sql: str) -> list[tuple]:
        return self.duck.execute(sql).fetchall()

    def mismatch(self, view: str, reference: str | None = None) -> str | None:
        """None if the view equals DuckDB's answer, else a description.

        ``reference`` replaces the view's own SQL on the DuckDB side.
        """
        v = self.db.views[view]
        got, want = self.db.read(view), self.expected(reference or v.sql)
        if same_rows(got, want):
            return None
        a, b = canonical(got), canonical(want)
        return (
            f"{v.sql}\n  extra:   {[r for r in a if r not in b][:5]}"
            f"\n  missing: {[r for r in b if r not in a][:5]}\n  sizes: {len(a)} vs {len(b)}"
        )
