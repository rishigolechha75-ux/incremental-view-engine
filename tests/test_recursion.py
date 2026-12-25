"""Recursive views, especially deletions on cyclic data."""

import random

import pytest

from ivm import Database
from ivm import recursion as rec
from ivm.errors import IterationLimit, IvmError, Unsupported

REACH = """
WITH RECURSIVE reach(x, y) AS (
  SELECT a, b FROM edge UNION SELECT r.x, e.b FROM reach r JOIN edge e ON r.y = e.a
) SELECT x, y FROM reach"""


def graph(edges):
    db = Database()
    db.execute("CREATE TABLE edge (a BIGINT NOT NULL, b BIGINT NOT NULL)")
    db.insert("edge", edges)
    db.create_view("reach", REACH)
    return db


def closure(edges):
    """Transitive closure by breadth-first search, as an independent answer."""
    out = {}
    for a, b in edges:
        out.setdefault(a, set()).add(b)
    pairs = set()
    for start in out:
        seen, todo = set(), list(out[start])
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += out.get(n, ())
        pairs |= {(start, n) for n in seen}
    return pairs


def test_cycle_does_not_keep_itself_alive():
    db = graph([(1, 2), (2, 3), (3, 2)])
    assert (1, 3) in db.read("reach")
    db.delete("edge", [(1, 2)])
    assert set(db.read("reach")) == {(2, 3), (3, 2), (2, 2), (3, 3)}


def test_alternative_path_survives_deletion():
    db = graph([(1, 2), (2, 4), (1, 3), (3, 4)])
    commit = db.delete("edge", [(2, 4)])
    assert (1, 4) in db.read("reach")
    assert commit.changes["reach"] == {(2, 4): -1}


@pytest.mark.parametrize("seed", range(8))
def test_random_edits_match_breadth_first_search(seed):
    rng = random.Random(seed)
    edges = {(rng.randrange(12), rng.randrange(12)) for _ in range(18)}
    db = graph(edges)
    for _ in range(40):
        with db.transaction() as tx:
            for _ in range(rng.randint(1, 4)):
                e = (rng.randrange(12), rng.randrange(12))
                (tx.delete if e in edges else tx.insert)("edge", [e])
                edges ^= {e}
        assert set(db.read("reach")) == closure(edges)


def test_state_is_empty_after_deleting_everything():
    """History entries must cancel exactly; leftovers would be a memory leak."""
    rng = random.Random(3)
    edges = [(rng.randrange(10), rng.randrange(10)) for _ in range(30)]
    db = graph(edges)
    rng.shuffle(edges)
    for e in edges:
        db.delete("edge", [e])
    assert db.read("reach") == [] and db.circuit.state_rows() == 0


def test_recursion_through_negation_is_rejected():
    db = graph([])
    with pytest.raises(Unsupported):
        db.create_view("w", """
            WITH RECURSIVE w(x) AS (SELECT a FROM edge UNION
              SELECT e.a FROM edge e WHERE NOT EXISTS (SELECT 1 FROM w WHERE w.x = e.b))
            SELECT x FROM w""")


def test_endless_recursion_is_stopped(monkeypatch):
    monkeypatch.setattr(rec, "MAX_ITERATIONS", 50)
    db = Database()
    db.execute("CREATE TABLE s (n BIGINT)")
    db.create_view(
        "v", "WITH RECURSIVE c(n) AS (SELECT n FROM s UNION SELECT n + 1 FROM c) SELECT n FROM c"
    )
    with pytest.raises(IterationLimit):
        db.execute("INSERT INTO s VALUES (1)")
    with pytest.raises(IvmError):
        db.read("v")
