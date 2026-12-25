"""Maintaining reachability in the real airline network while airports close.

Each trial closes one airport (deletes every route touching it) and reopens it.

* world: airports reachable from one hub, over the whole network
* india: every connected pair of airports, over domestic Indian routes

Baselines: DuckDB rerunning the recursive query, and a maintainer that only
counts derivations. The counting maintainer is the obvious cheap design; the
benchmark shows how often it is wrong on real, cyclic data.

    python -m benchmarks.bench_recursion
"""

from __future__ import annotations

import random
import statistics

import duckdb

from ivm import Database, flights

from .common import environment, median_ms, quiet_gc, save, timed

SINGLE = """
WITH RECURSIVE reach(code) AS (
  SELECT dst FROM edge WHERE src = 'BOM'
  UNION SELECT e.dst FROM reach r JOIN edge e ON e.src = r.code
) SELECT code FROM reach"""
PAIRS = """
WITH RECURSIVE reach(src, dst) AS (
  SELECT src, dst FROM edge
  UNION SELECT r.src, e.dst FROM reach r JOIN edge e ON e.src = r.dst
) SELECT src, dst FROM reach"""


class CountingReach:
    """Single-source reachability kept by derivation counts alone (incorrect on cycles).

    count[y] = number of edges x -> y with x reachable, plus one per seed edge.
    y is dropped only when its count falls to zero.
    """

    def __init__(self, source: str, edges):
        self.source, self.out, self.count = source, {}, {}
        self.change(edges, 1)

    def change(self, edges, w: int) -> None:
        todo = []
        for s, d in edges:
            targets = self.out.setdefault(s, set())
            (targets.add if w > 0 else targets.discard)(d)
            if s == self.source or self.count.get(s, 0) > 0:
                todo.append((d, w))
        while todo:
            node, dw = todo.pop()
            old = self.count.get(node, 0)
            self.count[node] = new = old + dw
            if node != self.source and (old > 0) != (new > 0):
                todo += [(t, dw) for t in self.out.get(node, ())]

    def rows(self) -> set[str]:
        return {n for n, c in self.count.items() if c > 0}


def run(name: str, sql: str, edges: list[tuple], closures: list[str], counting: bool) -> dict:
    db = Database()
    db.execute("CREATE TABLE edge (src VARCHAR NOT NULL, dst VARCHAR NOT NULL)")
    db.insert("edge", edges)
    create = timed(lambda: db.create_view("v", sql))
    quiet_gc()
    duck = duckdb.connect()
    duck.execute("SET threads = 1")
    duck.execute("CREATE TABLE edge (src VARCHAR, dst VARCHAR)")
    duck.executemany("INSERT INTO edge VALUES (?, ?)", edges)
    counter = CountingReach("BOM", edges) if counting else None

    close, reopen, recompute = [], [], []
    affected, lost, wrong, wrong_rows, mismatches = [], [], 0, 0, 0
    before = len(db.read("v"))
    for airport in closures:
        gone = [e for e in edges if airport in e]
        affected.append(len(gone))
        close.append(db.delete("edge", gone).seconds)
        duck.execute("DELETE FROM edge WHERE src = ? OR dst = ?", [airport, airport])
        got = set(db.read("v"))
        recompute.append(timed(lambda: duck.execute(sql).fetchall()))
        truth = set(duck.execute(sql).fetchall())
        mismatches += got != truth
        lost.append(before - len(truth))
        if counter:
            counter.change(gone, -1)
            stale = counter.rows() - {r[0] for r in truth}
            wrong += bool(stale)
            wrong_rows += len(stale)
            counter = CountingReach("BOM", edges)  # restart from a correct state
        reopen.append(db.insert("edge", gone).seconds)
        duck.executemany("INSERT INTO edge VALUES (?, ?)", gone)
        mismatches += len(db.read("v")) != before
    report = {
        "edges": len(edges),
        "view_rows": before,
        "state_rows": db.circuit.state_rows(),
        "closures": len(closures),
        "median_routes_removed": statistics.median(affected),
        "max_rows_lost": max(lost),
        "create_ms": round(create * 1000, 2),
        "close_ms_median": median_ms(close),
        "close_ms_max": round(max(close) * 1000, 3),
        "reopen_ms_median": median_ms(reopen),
        "duckdb_recompute_ms_median": median_ms(recompute),
        "speedup_close_vs_duckdb": round(
            statistics.median(recompute) / statistics.median(close), 1
        ),
        "engine_mismatches_with_duckdb": mismatches,
    }
    if counting:
        report["counting_maintainer"] = {
            "closures_with_wrong_answer": wrong,
            "stale_rows_total": wrong_rows,
        }
    print(name, report)
    return report


def main() -> None:
    airports, routes = flights.rows()
    edges = sorted({(s, d) for _, s, d in routes})
    indian = {a[0] for a in airports if a[3] == "India"}
    domestic = [e for e in edges if e[0] in indian and e[1] in indian]
    rng = random.Random(0)
    codes = sorted({c for e in edges for c in e} - {"BOM"})
    degree = {c: 0 for c in codes}
    for s, d in edges:
        for c in (s, d):
            if c in degree:
                degree[c] += 1
    hubs = sorted(codes, key=lambda c: -degree[c])[:50]
    save("recursion", {
        "environment": environment(),
        "source": "OpenFlights routes (ODbL 1.0)",
        "world_random_airports": run("world random", SINGLE, edges, rng.sample(codes, 150), True),
        "world_50_busiest_airports": run("world hubs", SINGLE, edges, hubs, True),
        "india_all_pairs": run(
            "india", PAIRS, domestic, sorted({c for e in domestic for c in e}), False
        ),
    })  # fmt: skip


if __name__ == "__main__":
    main()
