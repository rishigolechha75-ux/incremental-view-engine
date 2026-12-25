"""Behaviour of the public API: views, transactions, constraints, sharing."""

import datetime as dt
import math
from decimal import Decimal

import pytest

from ivm import Database, IvmError
from ivm.errors import BindError, ConstraintError, Unsupported


@pytest.fixture
def db():
    d = Database()
    d.execute("""
        CREATE TABLE emp (id BIGINT PRIMARY KEY, dept VARCHAR, pay DECIMAL(10,2));
        CREATE TABLE dept (name VARCHAR NOT NULL, city VARCHAR);
        INSERT INTO emp VALUES (1, 'a', 10.50), (2, 'a', 20.25), (3, 'b', 5), (4, NULL, 1);
        INSERT INTO dept VALUES ('a', 'Pune'), ('b', 'Mumbai'), ('c', 'Delhi');
    """)
    return d


def test_view_is_loaded_from_existing_rows_and_then_maintained(db):
    db.create_view("v", "SELECT dept, SUM(pay) AS total, COUNT(*) AS n FROM emp GROUP BY dept")
    assert set(db.read("v")) == {
        ("a", Decimal("30.75"), 2), ("b", Decimal("5.00"), 1), (None, Decimal("1.00"), 1),
    }  # fmt: skip
    commit = db.execute("DELETE FROM emp WHERE id = 2")[0]
    assert ("a", Decimal("10.50"), 1) in db.read("v")
    # Only the affected group is touched: one row out, one row in.
    assert sorted(commit.changes["v"].values()) == [-1, 1]


def test_group_disappears_with_its_last_row(db):
    db.create_view("v", "SELECT dept, COUNT(*) AS n FROM emp GROUP BY dept")
    db.execute("DELETE FROM emp WHERE dept = 'b'")
    assert "b" not in [r[0] for r in db.read("v")]


def test_global_aggregate_has_one_row_even_when_empty(db):
    db.create_view("v", "SELECT COUNT(*) AS n, SUM(pay) AS s, MIN(pay) AS m FROM emp")
    db.execute("DELETE FROM emp")
    assert db.read("v") == [(0, None, None)]
    db.execute("INSERT INTO emp VALUES (9, 'z', 2)")
    assert db.read("v") == [(1, Decimal("2.00"), Decimal("2.00"))]


def test_min_recovers_the_next_value_after_delete(db):
    db.create_view("v", "SELECT MIN(pay) AS lo, MAX(pay) AS hi FROM emp")
    db.execute("DELETE FROM emp WHERE id = 4; DELETE FROM emp WHERE id = 2")
    assert db.read("v") == [(Decimal("5.00"), Decimal("10.50"))]


def test_left_join_switches_between_match_and_null(db):
    db.create_view("v", "SELECT d.name, e.id FROM dept d LEFT JOIN emp e ON e.dept = d.name")
    assert ("c", None) in db.read("v")
    db.execute("INSERT INTO emp VALUES (7, 'c', 1)")
    assert ("c", 7) in db.read("v") and ("c", None) not in db.read("v")
    db.execute("DELETE FROM emp WHERE id = 7")
    assert ("c", None) in db.read("v")


def test_not_in_with_null_in_the_subquery_is_empty(db):
    db.create_view("v", "SELECT name FROM dept WHERE name NOT IN (SELECT dept FROM emp)")
    assert db.read("v") == []
    db.execute("DELETE FROM emp WHERE dept IS NULL")
    assert db.read("v") == [("c",)]


def test_float_sum_returns_to_the_exact_old_value():
    db = Database()
    db.execute("CREATE TABLE f (x DOUBLE); INSERT INTO f VALUES (0.1), (0.2), (0.3)")
    db.create_view("v", "SELECT SUM(x) AS s FROM f")
    before = db.read("v")
    assert before == [(math.fsum([0.1, 0.2, 0.3]),)]
    db.execute("INSERT INTO f VALUES (1e16), (-7.7e-9); DELETE FROM f WHERE x > 1e15 OR x < 0")
    assert db.read("v") == before


def test_top_k_pulls_in_the_next_row(db):
    db.create_view("v", "SELECT id, pay FROM emp ORDER BY pay DESC LIMIT 2")
    assert [r[0] for r in db.read("v")] == [2, 1]
    db.execute("DELETE FROM emp WHERE id = 2")
    assert [r[0] for r in db.read("v")] == [1, 3]


def test_transaction_applies_several_tables_at_once(db):
    db.create_view("v", "SELECT e.id FROM emp e JOIN dept d ON e.dept = d.name")
    seen = []
    db.subscribe("v", seen.append)
    db.execute("""
        BEGIN;
        INSERT INTO dept VALUES ('x', 'Goa');
        INSERT INTO emp VALUES (10, 'x', 1), (11, 'x', 1);
        DELETE FROM emp WHERE id = 11;
        COMMIT""")
    # One notification with the net effect, not one per statement.
    assert seen == [[((10,), 1)]]


def test_rollback_changes_nothing(db):
    db.create_view("v", "SELECT COUNT(*) AS n FROM emp")
    db.execute("BEGIN; DELETE FROM emp; ROLLBACK")
    assert db.read("v") == [(4,)]


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO emp VALUES (1, 'dup', 1)",
        "INSERT INTO emp VALUES (NULL, 'x', 1)",
        "INSERT INTO emp VALUES (20, 'x', 1), (20, 'y', 1)",
        "UPDATE emp SET id = 1",
        "INSERT INTO dept (city) VALUES ('Pune')",
        "INSERT INTO dept VALUES ('q')",
    ],
)
def test_constraint_violation_leaves_the_database_unchanged(db, sql):
    db.create_view("v", "SELECT * FROM emp LEFT JOIN dept ON dept = name")
    before = db.read("v")
    with pytest.raises(ConstraintError):
        db.execute(sql)
    assert db.read("v") == before
    db.execute("INSERT INTO emp VALUES (30, 'a', 1)")  # still usable
    assert len(db.read("v")) == len(before) + 1


def test_deleting_a_missing_row_is_rejected(db):
    with pytest.raises(ConstraintError):
        db.delete("dept", [("nope", "nowhere")])


def test_update_can_swap_keys(db):
    db.execute("DELETE FROM emp WHERE id > 2; UPDATE emp SET id = 3 - id")
    assert {(r[0], r[2]) for r in db.execute("SELECT * FROM emp")[0][1]} == {
        (2, Decimal("10.50")), (1, Decimal("20.25")),
    }  # fmt: skip


def test_equal_subplans_are_shared_and_released(db):
    base = "SELECT city, SUM(pay) AS s FROM emp JOIN dept ON dept = name GROUP BY city"
    db.create_view("a", base)
    alone, rows = len(db.circuit.vertices), db.circuit.state_rows()
    db.create_view("b", base + " HAVING SUM(pay) > 6")
    assert len(db.circuit.vertices) == alone + 1  # just the HAVING filter
    assert db.circuit.state_rows() == rows
    db.drop_view("a")
    db.execute("INSERT INTO emp VALUES (12, 'b', 2)")
    assert db.read("b") == [("Mumbai", Decimal("7.00")), ("Pune", Decimal("30.75"))]
    db.drop_view("b")
    assert not db.circuit.vertices


def test_view_over_view(db):
    db.create_view("totals", "SELECT dept, SUM(pay) AS s FROM emp GROUP BY dept")
    db.create_view("big", "SELECT dept FROM totals WHERE s > 6")
    assert db.read("big") == [("a",)]
    db.execute("INSERT INTO emp VALUES (8, 'b', 5)")
    assert db.read("big") == [("a",), ("b",)]
    assert db.execute("SELECT * FROM big")[0] == (["dept"], [("a",), ("b",)])
    with pytest.raises(ConstraintError):
        db.drop_table("emp")


def test_dates_and_case(db):
    db.execute("CREATE TABLE ev (d DATE); INSERT INTO ev VALUES ('2024-01-31'), ('2024-03-01')")
    db.create_view(
        "v",
        "SELECT CASE WHEN d <= DATE '2024-01-31' + INTERVAL '1' MONTH THEN 'early' "
        "ELSE 'late' END AS k, d FROM ev",
    )
    assert db.read("v") == [("early", dt.date(2024, 1, 31)), ("late", dt.date(2024, 3, 1))]


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("SELECT nope FROM emp", BindError),
        ("SELECT id FROM missing", BindError),
        ("SELECT dept, pay FROM emp GROUP BY dept", BindError),
        ("SELECT id FROM emp WHERE dept > 3", BindError),
        ("SELECT name, name FROM dept, emp WHERE id IN (SELECT 1, 2)", BindError),
        ("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM emp", Unsupported),
        ("SELECT id FROM emp WHERE id = 1 OR EXISTS (SELECT 1 FROM dept)", Unsupported),
        ("SELECT id FROM emp EXCEPT ALL SELECT id FROM emp", Unsupported),
    ],
)
def test_bad_queries_fail_before_touching_state(db, sql, error):
    with pytest.raises(error):
        db.create_view("v", sql)
    assert "v" not in db.views and not db.circuit.vertices


def test_engine_stops_after_an_internal_failure(db):
    db.create_view("v", "SELECT * FROM emp")

    def broken(_):
        raise RuntimeError("boom")

    next(iter(db.circuit.vertices.values())).op.step = broken
    with pytest.raises(RuntimeError):
        db.execute("DELETE FROM emp")
    with pytest.raises(IvmError, match="stopped"):
        db.read("v")
