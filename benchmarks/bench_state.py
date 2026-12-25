"""Memory held by the views, what operator sharing saves, and float drift.

    python -m benchmarks.bench_state --scale 0.02
"""

from __future__ import annotations

import argparse
import random
from fractions import Fraction

from harness import tpch
from ivm import Database

from .common import environment, save


def sharing(scale: float) -> dict:
    """State of all 22 TPC-H views installed together versus one at a time."""
    con = tpch.generate(scale)
    db, queries = tpch.load(con), tpch.queries(con)
    alone_rows = alone_ops = 0
    for n, sql in queries.items():
        db.create_view(f"q{n}", sql)
        alone_rows += db.circuit.state_rows()
        alone_ops += len(db.circuit.vertices)
        db.drop_view(f"q{n}")
    for n, sql in queries.items():
        db.create_view(f"q{n}", sql)
    return {
        "scale_factor": scale,
        "base_rows": sum(len(t.rows) for t in db.tables.values()),
        "operators_separate": alone_ops,
        "operators_shared": len(db.circuit.vertices),
        "state_rows_separate": alone_rows,
        "state_rows_shared": db.circuit.state_rows(),
    }


def drift(steps: int) -> dict:
    """Insert and delete random doubles, then compare the maintained sum with the truth."""
    rng = random.Random(0)
    db = Database()
    db.execute("CREATE TABLE f (id BIGINT NOT NULL, x DOUBLE NOT NULL)")
    db.create_view("s", "SELECT SUM(x) AS s FROM f")
    live, naive = [], 0.0
    for i in range(steps):
        if live and rng.random() < 0.5:
            j = rng.randrange(len(live))
            live[j], live[-1] = live[-1], live[j]
            row = live.pop()
            db.delete("f", [row])
            naive -= row[1]
        else:
            row = (i, rng.uniform(-1, 1) * 10 ** rng.randint(-6, 9))
            live.append(row)
            db.insert("f", [row])
            naive += row[1]
    truth = float(sum(Fraction(x) for _, x in live))
    return {
        "changes": steps,
        "rows_left": len(live),
        "true_sum": truth,
        "engine_error": abs(db.read("s")[0][0] - truth),
        "running_float_total_error": abs(naive - truth),
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--scale", type=float, default=0.02)
    a.add_argument("--steps", type=int, default=200_000)
    args = a.parse_args()
    report = {"environment": environment(), "sharing": sharing(args.scale),
              "float_sum": drift(args.steps)}  # fmt: skip
    print(report)
    save("state", report)


if __name__ == "__main__":
    main()
