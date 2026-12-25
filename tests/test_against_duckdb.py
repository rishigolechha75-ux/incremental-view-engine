"""Differential tests: DuckDB recomputes every answer independently."""

import pytest

from harness import mutants, tpch
from harness.fuzz import run_seed
from harness.oracle import same_rows


@pytest.mark.parametrize("block", range(8))
def test_random_queries(block):
    """Seeds here are disjoint from the ones used for the saved fuzz report."""
    for seed in range(50_000 + block * 40, 50_040 + block * 40):
        status, detail, _ = run_seed(seed, transactions=6)
        assert status == "ok", detail


@pytest.fixture(scope="module")
def warehouse():
    con = tpch.generate(0.005)
    return con, tpch.load(con), tpch.queries(con), tpch.Workload(con)


def test_all_tpch_queries_stay_correct_under_refresh(warehouse):
    con, db, queries, work = warehouse
    for n, sql in queries.items():
        db.create_view(f"q{n}", sql)
    for size in (0, 1, 7, 60):
        delta = work.batch(size)
        db.apply(delta)
        tpch.apply_to_duckdb(con, delta)
        wrong = []
        for n, sql in queries.items():
            width = len(db.views[f"q{n}"].query.names)
            expected = con.execute(tpch.reference(sql, width)).fetchall()
            if not same_rows(db.read(f"q{n}"), expected):
                wrong.append(n)
        assert wrong == []


@pytest.mark.parametrize("name", ["join_uses_new_state", "recursion_ignores_iterations"])
def test_fuzzer_catches_planted_bugs(name):
    assert mutants.seeds_until_caught(name, limit=400) is not None
