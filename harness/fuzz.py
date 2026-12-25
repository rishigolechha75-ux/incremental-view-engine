"""Differential fuzzing: random queries and random transactions, checked against DuckDB.

For each seed: create three small tables, define one random view over them,
then apply random transactions. After every transaction the maintained view
must equal DuckDB's from-scratch answer.

    python -m harness.fuzz --queries 2000 --transactions 12
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ivm.errors import Unsupported

from .oracle import Mirror

DDL = """
CREATE TABLE r (a BIGINT, b BIGINT, c DECIMAL(8,2), s VARCHAR);
CREATE TABLE t (k BIGINT NOT NULL, b BIGINT, d DATE, x DOUBLE);
CREATE TABLE u (k BIGINT PRIMARY KEY, v BIGINT, s VARCHAR NOT NULL);
"""
COLUMNS = {
    "r": {"a": "int", "b": "int", "c": "dec", "s": "str"},
    "t": {"k": "int", "b": "int", "d": "date", "x": "float"},
    "u": {"k": "int", "v": "int", "s": "str"},
}
WORDS = ["ab", "abc", "b", "ba", "cab", ""]


class QueryGenerator:
    """Builds random SQL from the supported subset, tracking which features it used."""

    def __init__(self, rng: random.Random):
        self.r = rng
        self.features: set[str] = set()
        self.n = 0
        self.reference: str | None = None  # query for DuckDB, when it must differ

    def chance(self, p: float) -> bool:
        return self.r.random() < p

    def use(self, feature: str) -> None:
        self.features.add(feature)

    def literal(self, kind: str) -> str:
        r = self.r
        if kind == "int":
            return str(r.randint(0, 4))
        if kind == "dec":
            return f"{r.randint(-3, 6)}.{r.choice(['00', '25', '5', '75'])}"
        if kind == "float":
            return f"CAST({r.randint(-4, 8) / 4} AS DOUBLE)"
        if kind == "date":
            return f"DATE '2024-01-0{r.randint(1, 6)}'"
        return "'" + r.choice(WORDS) + "'"

    # Scopes are lists of (sql name, kind).

    def pick(self, scope, kinds) -> str | None:
        hits = [c for c, k in scope if k in kinds]
        return self.r.choice(hits) if hits else None

    def scalar(self, scope, depth: int = 0) -> tuple[str, str]:
        """A random non-aggregate expression and its kind."""
        c, kind = self.r.choice(scope)
        if depth > 1 or self.chance(0.6):
            return c, kind
        if kind in ("int", "dec", "float"):
            other = self.pick(scope, ("int", kind)) if self.chance(0.5) else self.literal(kind)
            choice = self.r.randrange(5)
            if choice == 0:
                self.use("case")
                return f"CASE WHEN {self.predicate(scope, 2)} THEN {c} ELSE {other} END", kind
            if choice == 1:
                self.use("coalesce")
                return f"COALESCE({c}, {self.literal(kind)})", kind
            if choice == 2:
                return f"(-{c})", kind
            return f"({c} {self.r.choice('+-*')} {other})", kind
        if kind == "str":
            return self.r.choice([f"SUBSTRING({c}, 1, 1)", f"UPPER({c})", f"({c} || 'z')"]), kind
        return f"EXTRACT(DAY FROM {c})", "int"

    def predicate(self, scope, depth: int = 0) -> str:
        r = self.r
        if depth < 2 and self.chance(0.3):
            a, b = self.predicate(scope, depth + 1), self.predicate(scope, depth + 1)
            return r.choice([f"({a} OR {b})", f"({a} AND {b})", f"NOT ({a})"])
        c, kind = r.choice(scope)
        choice = r.randrange(6)
        if choice == 0:
            return f"{c} IS {r.choice(['', 'NOT '])}NULL"
        if choice == 1:
            items = [self.literal(kind) for _ in range(r.randint(1, 3))]
            if self.chance(0.15):
                items.append("NULL")
            return f"{c} {r.choice(['', 'NOT '])}IN ({', '.join(items)})"
        if choice == 2 and kind == "str":
            pattern = r.choice(["a%", "%b", "%a%", "_b%", "%"])
            return f"{c} {r.choice(['', 'NOT '])}LIKE '{pattern}'"
        if choice == 3:
            return f"{c} BETWEEN {self.literal(kind)} AND {self.literal(kind)}"
        other = self.pick(scope, (kind,)) if self.chance(0.3) else self.literal(kind)
        return f"{c} {r.choice(['=', '<>', '<', '<=', '>', '>='])} {other}"

    def table(self) -> tuple[str, list]:
        name = self.r.choice(["r", "t", "u"])
        self.n += 1
        alias = f"{name}{self.n}"
        return f"{name} AS {alias}", [(f"{alias}.{c}", k) for c, k in COLUMNS[name].items()]

    def source(self, depth: int) -> tuple[str, list]:
        """One FROM item: a table or a derived table."""
        if depth > 0 and self.chance(0.2):
            self.use("derived table")
            sql, kinds = self.select(depth - 1, limited=self.chance(0.2))
            self.n += 1
            alias = f"q{self.n}"
            return f"({sql}) AS {alias}", [(f"{alias}.c{i}", k) for i, k in enumerate(kinds)]
        return self.table()

    def join_condition(self, left, right) -> str:
        for _ in range(8):
            c, kind = self.r.choice(left)
            other = self.pick(right, (kind,))
            if other:
                cond = f"{c} = {other}"
                if self.chance(0.25):
                    self.use("join residual")
                    cond += f" AND {self.predicate(left + right, 2)}"
                return cond
        return self.predicate(left + right, 2)

    def from_clause(self, depth: int) -> tuple[str, list]:
        sql, scope = self.source(depth)
        for _ in range(self.r.choice([0, 0, 1, 1, 2])):
            item, more = self.source(depth)
            kind = self.r.choice(["JOIN", "JOIN", "JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
            self.use(kind.lower())
            sql += f" {kind} {item} ON {self.join_condition(scope, more)}"
            scope = scope + more
        return sql, scope

    def subquery_predicate(self, scope) -> str:
        """EXISTS, IN or a scalar comparison, correlated or not."""
        item, inner = self.table()
        where = []
        if self.chance(0.6):
            c, kind = self.r.choice(inner)
            other = self.pick(scope, (kind,))
            if other:
                self.use("correlated subquery")
                where.append(f"{c} = {other}")
        equality_only = len(where)
        if self.chance(0.4):
            where.append(self.predicate(inner, 2))
        choice = self.r.randrange(3)
        if choice == 0:
            self.use("exists")
            if equality_only and self.chance(0.3):
                a, b = self.pick(inner, ("int",)), self.pick(scope, ("int",))
                if a and b:
                    where.append(f"{a} <> {b}")
            body = f"SELECT 1 FROM {item}" + self._where(where)
            return f"{self.r.choice(['', 'NOT '])}EXISTS ({body})"
        c, kind = self.r.choice(scope)
        if choice == 1:
            target = self.pick(inner, (kind,))
            if target:
                word = self.r.choice(["IN", "NOT IN"])
                self.use(word.lower() + " subquery")
                if word == "NOT IN" and equality_only:
                    where = where[1:]
                return f"{c} {word} (SELECT {target} FROM {item}{self._where(where)})"
        self.use("scalar subquery")
        num = self.pick(scope, ("int",)) or "1"
        value = self.pick(inner, ("int",))
        fn = self.r.choice(["MAX", "MIN", "SUM", "COUNT"])
        op = self.r.choice(["=", "<", ">", "<="])
        return f"{num} {op} (SELECT {fn}({value}) FROM {item}{self._where(where)})"

    @staticmethod
    def _where(conds) -> str:
        return f" WHERE {' AND '.join(conds)}" if conds else ""

    def aggregate(self, scope) -> tuple[str, str]:
        fn = self.r.choice(["COUNT(*)", "COUNT", "SUM", "AVG", "MIN", "MAX", "DISTINCT"])
        if fn == "COUNT(*)":
            return fn, "int"
        numeric = self.pick(scope, ("int", "dec", "float"))
        c, kind = self.r.choice(scope)
        if fn == "DISTINCT":
            self.use("count distinct")
            return f"COUNT(DISTINCT {c})", "int"
        if fn == "COUNT":
            return f"COUNT({c})", "int"
        if fn in ("MIN", "MAX"):
            self.use("min/max")
            return f"{fn}({c})", kind
        if numeric is None:
            return "COUNT(*)", "int"
        kind = dict(scope)[numeric]
        if fn == "AVG":
            return f"AVG({numeric})", "float"
        extra = f" FILTER (WHERE {self.predicate(scope, 2)})" if self.chance(0.2) else ""
        if kind == "dec":
            # DuckDB types SUM as DECIMAL(38, s). Merging that with a column of
            # larger scale would exceed 38 digits, so it rounds the values. The
            # engine has no digit limit and does not round; the cast avoids
            # comparing the two rules.
            return f"CAST(SUM({numeric}){extra} AS DECIMAL(18,2))", kind
        return f"SUM({numeric}){extra}", kind

    def select(self, depth: int, limited: bool = False, arity=None) -> tuple[str, list[str]]:
        source, scope = self.from_clause(depth)
        where = [self.predicate(scope) for _ in range(self.r.choice([0, 0, 1, 2]))]
        if self.chance(0.3):
            where.append(self.subquery_predicate(scope))
        width = arity or self.r.randint(1, 3)
        tail, distinct = "", ""
        if self.chance(0.45):
            self.use("group by")
            keys = [self.scalar(scope) for _ in range(self.r.randint(0, min(2, width)))]
            aggs = [self.aggregate(scope) for _ in range(width - len(keys))]
            items = keys + aggs
            if keys:
                tail = f" GROUP BY {', '.join(str(i + 1) for i in range(len(keys)))}"
            if self.chance(0.3):
                self.use("having")
                having = self.r.choice(
                    ["COUNT(*) > 1", "COUNT(*) < 4", f"MIN({scope[0][0]}) IS NOT NULL"]
                )
                tail += f" HAVING {having}"
        else:
            items = [self.scalar(scope) for _ in range(width)]
            if self.chance(0.25):
                self.use("distinct")
                distinct = "DISTINCT "
        cols = ", ".join(f"{sql} AS c{i}" for i, (sql, _) in enumerate(items))
        if limited:
            # Ordering by every column makes the answer unique.
            self.use("top-k")
            order = [
                f"{i + 1} {self.r.choice(['ASC', 'DESC'])} NULLS {self.r.choice(['FIRST', 'LAST'])}"
                for i in range(width)
            ]
            self.r.shuffle(order)
            tail += f" ORDER BY {', '.join(order)} LIMIT {self.r.randint(1, 5)}"
            if self.chance(0.3):
                tail += f" OFFSET {self.r.randint(1, 3)}"
        return f"SELECT {distinct}{cols} FROM {source}{self._where(where)}{tail}", [
            k for _, k in items
        ]

    def recursive(self) -> str:
        """Reachability-style recursion over the graph formed by r(a, b)."""
        self.use("recursive")
        extra = self.r.choice(["", " WHERE e.c > 0", " AND e.s IS NOT NULL", " WHERE g.x <> e.b"])
        seed = self.r.choice(["", " WHERE a = 1", " WHERE b IS NOT NULL"])
        form = self.r.randrange(4)
        if form == 0:
            step = f"SELECT g.x, e.b FROM g JOIN r AS e ON g.y = e.a{extra}"
        elif form == 1:  # non-linear: joins the recursive relation with itself
            step = "SELECT g.x, h.y FROM g JOIN g AS h ON g.y = h.x"
        elif form == 2:  # two external tables in the step
            step = f"SELECT g.x, t.b FROM g JOIN r AS e ON g.y = e.a JOIN t ON t.k = e.b{extra}"
        else:  # bounded path counting with bag semantics
            head = f"SELECT a, b, 1 FROM r{seed}"
            step = "SELECT g.x, e.b, g.n + 1 FROM g JOIN r AS e ON g.y = e.a WHERE g.n < 3"
            return (
                f"WITH RECURSIVE g(x, y, n) AS ({head} UNION ALL {step}) "
                "SELECT x, n, COUNT(*) AS c FROM g GROUP BY x, n"
            )
        head = f"WITH RECURSIVE g(x, y) AS (SELECT a, b FROM r{seed} UNION "
        tail = self.r.choice(
            [") SELECT * FROM g", ") SELECT x, COUNT(*) AS n, MIN(y) AS m FROM g GROUP BY x"]
        )
        if form == 1:
            # DuckDB joins only the newest rows of g with each other, which is
            # not the least fixed point. Give it the equivalent linear closure.
            linear = f"SELECT g.x, e.b FROM g JOIN (SELECT a, b FROM r{seed}) AS e ON g.y = e.a"
            self.reference = head + linear + tail
        return head + step + tail

    def query(self) -> str:
        roll = self.r.random()
        if roll < 0.12:
            return self.recursive()
        if roll < 0.25:
            op = self.r.choice(["UNION ALL", "UNION", "EXCEPT", "INTERSECT"])
            self.use(op.lower())
            a, kinds = self.select(0, arity=2)
            for _ in range(200):
                b, other = self.select(0, arity=2)
                if other == kinds:
                    return f"{a} {op} {b}"
            return a
        return self.select(1, limited=self.chance(0.2))[0]


class DataGenerator:
    """Random transactions with small domains, so rows collide and joins match."""

    def __init__(self, rng: random.Random):
        self.r = rng

    def _maybe(self, v, p=0.2):
        return None if self.r.random() < p else v

    def row(self, table: str, taken: set) -> tuple | None:
        r = self.r
        if table == "r":
            c = self._maybe(f"{r.randint(-3, 6)}.{r.choice(['00', '25', '50', '75'])}")
            word = self._maybe(r.choice(WORDS))
            return self._maybe(r.randint(0, 4)), self._maybe(r.randint(0, 4)), c, word
        if table == "t":
            d = self._maybe(f"2024-01-0{r.randint(1, 6)}")
            x = self._maybe(r.randint(-4, 8) / 4)
            return r.randint(0, 4), self._maybe(r.randint(0, 4)), d, x
        free = [k for k in range(7) if k not in taken]
        if not free:
            return None
        return r.choice(free), self._maybe(r.randint(0, 4)), r.choice(WORDS)

    @staticmethod
    def sql(values) -> str:
        return ", ".join("NULL" if v is None else f"'{v}'" if isinstance(v, str) else str(v)
                         for v in values)  # fmt: skip

    def statements(self, contents) -> list[str]:
        """One transaction. ``contents(table)`` lists the rows visible right now."""
        r, out = self.r, []
        for _ in range(r.randint(1, 3)):
            table = r.choice(["r", "r", "t", "u"])
            taken = {row[0] for row in contents(table)} if table == "u" else set()
            kind = r.random()
            if table == "u" and any(" u" in s for s in out):
                continue  # keep the key bookkeeping simple: one change to u at a time
            if kind < 0.55:
                rows = []
                for _ in range(r.choice([1, 1, 2, 6])):
                    row = self.row(table, taken)
                    if row:
                        rows.append(f"({self.sql(row)})")
                        taken.add(row[0])
                if rows:
                    out.append(f"INSERT INTO {table} VALUES {', '.join(rows)}")
            elif kind < 0.85:
                column = {"r": "a", "t": "k", "u": "k"}[table]
                out.append(f"DELETE FROM {table} WHERE {column} = {r.randint(0, 4)}")
            elif kind < 0.97:
                column = {"r": "b", "t": "b", "u": "v"}[table]
                out.append(
                    f"UPDATE {table} SET {column} = {column} + {r.choice([-1, 1])} "
                    f"WHERE {column} <= {r.randint(0, 4)}"
                )
            else:
                out.append(f"DELETE FROM {table}")
        return out


def run_seed(seed: int, transactions: int) -> tuple[str, str, list[str]]:
    """Returns (status, detail, features); status is ok, unsupported or mismatch."""
    rng = random.Random(seed)
    generator = QueryGenerator(rng)
    sql = generator.query()
    data = DataGenerator(random.Random(seed + 1_000_000_007))
    mirror = Mirror(DDL)
    features = sorted(generator.features)

    def transact() -> list[str]:
        statements = data.statements(lambda t: [r for r in mirror.db.tables[t].rows])
        mirror.execute("BEGIN; " + "; ".join([*statements, "COMMIT"]))
        return statements

    # Half the views start on empty tables, half on populated ones.
    for _ in range(rng.choice([0, 6])):
        transact()
    try:
        mirror.db.create_view("v", sql)
    except Unsupported as e:
        return "unsupported", str(e), features
    except Exception as e:  # noqa: BLE001
        return "error", f"seed {seed}: {type(e).__name__}: {e}\n{sql}", features
    history: list[str] = []
    for step in range(transactions + 1):
        problem = mirror.mismatch("v", generator.reference)
        if problem:
            return "mismatch", f"seed {seed} step {step}\n{problem}\n  last: {history}", features
        if step < transactions:
            try:
                history = transact()
            except Exception as e:  # noqa: BLE001
                return "error", f"seed {seed}: {type(e).__name__}: {e}\n{sql}", features
    return "ok", "", features


def run_range(args) -> list:
    start, stop, transactions = args
    return [run_seed(s, transactions) for s in range(start, stop)]


def campaign(queries: int, transactions: int, start: int = 0, workers: int | None = None) -> dict:
    """Fuzz ``queries`` seeds in parallel and summarise the outcome."""
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    size = max(1, min(50, queries // workers + 1))
    jobs = [
        (s, min(s + size, start + queries), transactions)
        for s in range(start, start + queries, size)
    ]
    began = time.perf_counter()
    status, features, problems = Counter(), Counter(), []
    with ProcessPoolExecutor(workers) as pool:
        for results in pool.map(run_range, jobs):
            for s, detail, used in results:
                status[s] += 1
                if s == "ok":
                    features.update(used)
                elif s != "unsupported":
                    problems.append(detail)
    return {
        "queries": queries,
        "transactions_per_query": transactions,
        "comparisons_with_duckdb": status["ok"] * (transactions + 1),
        "status": dict(status),
        "features_in_passing_queries": dict(sorted(features.items())),
        "problems": problems[:20],
        "seconds": round(time.perf_counter() - began, 1),
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--queries", type=int, default=2000)
    a.add_argument("--transactions", type=int, default=12)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    result = campaign(args.queries, args.transactions, args.start)
    for problem in result["problems"][:6]:
        print(problem, "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "problems"}, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(1 if result["problems"] else 0)


if __name__ == "__main__":
    main()
