"""Latency of maintaining each TPC-H query versus recomputing it.

For every query: create the view, apply transactions of several sizes, and
time the maintenance work. The baselines answer the same question by running
the query again: DuckDB (vectorised C++, one thread and all threads) and this
engine building the view from scratch (``create_ms``). Applying the change to
the base tables is left out of all timings. After the last transaction the view
is compared with DuckDB.

Transactions replace orders and their line items. Q2, Q11 and Q16 read neither
table, so for them a transaction updates about as many partsupp rows instead;
otherwise their maintenance would be a meaningless no-op.

    python -m benchmarks.bench_tpch --scale 0.1
"""

from __future__ import annotations

import argparse
import statistics

from harness import tpch
from harness.oracle import same_rows

from .common import environment, median_ms, quiet_gc, save, timed

# orders replaced per transaction -> number of transactions timed
BATCHES = {1: 30, 10: 20, 100: 8, 1000: 3, 10000: 1}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--scale", type=float, default=0.1)
    args = a.parse_args()

    con = tpch.generate(args.scale)
    queries, work = tpch.queries(con), tpch.Workload(con)
    db = tpch.load(con)
    rows = {t: len(db.tables[t].rows) for t in tpch.TABLES}
    results, changed = {}, {b: [] for b in BATCHES}
    for n, sql in queries.items():
        create = timed(lambda n=n, s=sql: db.create_view(f"q{n}", s))
        on_orders = "orders" in sql or "lineitem" in sql
        r: dict = {
            "create_ms": round(create * 1000, 2),
            "changes_to": "orders, lineitem" if on_orders else "partsupp",
        }
        quiet_gc()
        r["state_rows"] = db.circuit.state_rows()
        r["result_rows"] = len(db.read(f"q{n}"))
        r["maintain_ms"], r["max_ms"] = {}, {}
        for size, repeats in BATCHES.items():
            samples = []
            for _ in range(repeats):
                delta = work.batch(size) if on_orders else work.supply_batch(5 * size)
                changed[size].append(sum(len(d) for d in delta.values()))
                samples.append(db.apply(delta).seconds)
            r["maintain_ms"][size] = median_ms(samples)
            r["max_ms"][size] = round(max(samples) * 1000, 4)
        results[n] = r
        r["view"] = db.read(f"q{n}")
        # Bring DuckDB to the same contents only once per query, in bulk.
        for t in ("orders", "lineitem") if on_orders else ("partsupp",):
            sync(con, db, t)
        con.execute("SET threads = 1")
        runs = [timed(lambda s=sql: con.execute(s).fetchall()) for _ in range(6)][1:]
        r["duckdb_1_thread_ms"] = median_ms(runs)
        con.execute("RESET threads")
        runs = [timed(lambda s=sql: con.execute(s).fetchall()) for _ in range(6)][1:]
        r["duckdb_all_threads_ms"] = median_ms(runs)
        r["correct_after_updates"] = same_rows(
            r.pop("view"), con.execute(tpch.reference(sql, len(con.description))).fetchall()
        )
        db.drop_view(f"q{n}")
        m = r["maintain_ms"]
        r["speedup_vs_duckdb_1_thread"] = {b: round(r["duckdb_1_thread_ms"] / m[b], 2) for b in m}
        ok = r["correct_after_updates"]
        print(f"Q{n}: maintain {m} duckdb {r['duckdb_1_thread_ms']} ok={ok}", flush=True)

    def geomean(size: int) -> float:
        values = [r["speedup_vs_duckdb_1_thread"][size] for r in results.values()]
        return round(statistics.geometric_mean(values), 2)

    save(f"tpch_sf{args.scale}", {
        "environment": environment(),
        "scale_factor": args.scale,
        "table_rows": rows,
        "transactions_per_batch_size": BATCHES,
        "median_changed_rows": {b: int(statistics.median(c)) for b, c in changed.items()},
        "geomean_speedup_vs_duckdb_1_thread": {b: geomean(b) for b in BATCHES},
        "queries_faster_than_duckdb_1_thread": {
            b: sum(r["speedup_vs_duckdb_1_thread"][b] > 1 for r in results.values())
            for b in BATCHES
        },
        "all_correct": all(r["correct_after_updates"] for r in results.values()),
        "queries": results,
    })  # fmt: skip


def sync(con, db, table: str) -> None:
    """Replace DuckDB's copy of ``table`` with the engine's current rows."""
    import pyarrow as pa

    cols = tpch.columns(con, table)
    data = list(zip(*db.tables[table].rows, strict=True))
    raw = pa.table({c: list(v) for (c, _, _), v in zip(cols, data, strict=True)})
    con.register("raw_rows", raw)
    items = [
        f"CAST({c} / {10**t.scale}.0 AS DECIMAL(15,{t.scale})) AS {c}" if t.kind == "dec" else c
        for c, t, _ in cols
    ]
    con.execute(f"DELETE FROM {table}; INSERT INTO {table} SELECT {', '.join(items)} FROM raw_rows")
    con.unregister("raw_rows")


if __name__ == "__main__":
    main()
