"""Tables, views and transactions: the public API of the engine."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from . import plan as p
from . import types as ty
from .binder import Binder, Scope
from .circuit import Circuit
from .errors import BindError, ConstraintError, IvmError, Unsupported
from .expr import CodeGen, convert
from .operators import sort_key
from .planner import Planner, Query
from .stats import Estimator
from .zset import ZSet, add_into, add_row


@dataclass
class Table:
    name: str
    columns: list[str]
    types: list[ty.Type]
    nullable: list[bool]
    key: tuple[int, ...] = ()
    rows: ZSet = field(default_factory=dict)
    by_key: dict[tuple, tuple] = field(default_factory=dict)

    @property
    def schema(self) -> tuple[p.Column, ...]:
        return tuple(zip(self.types, self.nullable, strict=True))

    def encode(self, values: Sequence) -> tuple:
        if len(values) != len(self.columns):
            raise ConstraintError(
                f"{self.name} has {len(self.columns)} columns, got {len(values)} values"
            )
        row = tuple(map(ty.encode, self.types, values, self.columns))
        for v, nullable, c in zip(row, self.nullable, self.columns, strict=True):
            if v is None and not nullable:
                raise ConstraintError(f"{self.name}.{c} cannot be NULL")
        return row


@dataclass
class View:
    name: str
    sql: str
    query: Query
    plan: p.Node  # optimised plan; its vertex in the circuit produces this view
    rows: ZSet
    listeners: list[Callable[[list[tuple[tuple, int]]], None]] = field(default_factory=list)


@dataclass
class Commit:
    """Result of a transaction: how each view changed and how long it took."""

    changes: dict[str, ZSet]
    seconds: float


class Transaction:
    """Collects row changes; nothing is visible until ``commit``.

    Use as a context manager: leaving the block commits, an exception discards.
    """

    def __init__(self, db: Database):
        self.db = db
        self.deltas: dict[str, ZSet] = {}
        self.result: Commit | None = None

    def _change(self, table: Table, row: tuple, w: int) -> None:
        add_row(self.deltas.setdefault(table.name, {}), row, w)

    def insert(self, table: str, rows: Iterable[Sequence]) -> None:
        t = self.db.table(table)
        for values in rows:
            self._change(t, t.encode(values), 1)

    def delete(self, table: str, rows: Iterable[Sequence]) -> None:
        """Delete one copy of each given row."""
        t = self.db.table(table)
        for values in rows:
            self._change(t, t.encode(values), -1)

    def contents(self, table: Table) -> ZSet:
        """The table as this transaction sees it."""
        delta = self.deltas.get(table.name)
        return add_into(dict(table.rows), delta) if delta else table.rows

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, kind, *_) -> None:
        if kind is None:
            self.result = self.db.apply(self.deltas)


class Database:
    def __init__(self) -> None:
        self.tables: dict[str, Table] = {}
        self.views: dict[str, View] = {}
        self.circuit = Circuit()
        self.failed: str | None = None
        self._open: Transaction | None = None  # explicit BEGIN ... COMMIT

    # -- catalog ------------------------------------------------------------

    def table(self, name: str) -> Table:
        try:
            return self.tables[name.lower()]
        except KeyError:
            raise BindError(f"unknown table {name}") from None

    def view(self, name: str) -> View:
        try:
            return self.views[name.lower()]
        except KeyError:
            raise BindError(f"unknown view {name}") from None

    def create_table(self, name: str, columns: Sequence[tuple], key: Sequence[str] = ()) -> None:
        """Create a table from ``(name, type)`` or ``(name, type, nullable)`` tuples."""
        name = name.lower()
        if name in self.tables or name in self.views:
            raise BindError(f"{name} already exists")
        names = [c[0].lower() for c in columns]
        if len(set(names)) != len(names):
            raise BindError(f"duplicate column in {name}")
        key_ix = tuple(names.index(k.lower()) for k in key)
        nullable = [
            (c[2] if len(c) > 2 else True) and i not in key_ix for i, c in enumerate(columns)
        ]
        self.tables[name] = Table(name, names, [c[1] for c in columns], nullable, key_ix)

    def relation(self, name: str) -> tuple[p.Node, list[str]] | None:
        """Planner hook: base tables are scanned, views are inlined."""
        if name in self.tables:
            t = self.tables[name]
            return p.Scan(name, tuple(range(len(t.columns))), t.schema), t.columns
        if name in self.views:
            q = self.views[name].query
            return q.plan, q.names
        return None

    def _plan(self, node: exp.Expression) -> tuple[Query, p.Node]:
        contents = {n: t.rows for n, t in self.tables.items()}
        q = Planner(self, Estimator(contents)).query(node)
        return q, p.optimize(q.plan)

    def create_view(self, name: str, sql: str | exp.Expression) -> View:
        """Define a view, compute it once, and keep it up to date from then on."""
        self._check_usable()
        name = name.lower()
        if name in self.tables or name in self.views:
            raise BindError(f"{name} already exists")
        node = sqlglot.parse_one(sql, read="duckdb") if isinstance(sql, str) else sql
        query, plan = self._plan(node)
        rows = self.circuit.add(plan, {n: t.rows for n, t in self.tables.items()})
        view = View(name, node.sql(dialect="duckdb"), query, plan, dict(rows))
        self.views[name] = view
        return view

    def drop_view(self, name: str) -> None:
        view = self.view(name)
        self.circuit.remove(view.plan)
        del self.views[view.name]

    def drop_table(self, name: str) -> None:
        t = self.table(name)
        for v in self.circuit.vertices:
            if isinstance(v, p.Scan) and v.table == t.name:
                raise ConstraintError(f"a view depends on {t.name}")
        del self.tables[t.name]

    # -- transactions -------------------------------------------------------

    def transaction(self) -> Transaction:
        return Transaction(self)

    def insert(self, table: str, rows: Iterable[Sequence]) -> Commit:
        with self.transaction() as tx:
            tx.insert(table, rows)
        return tx.result

    def delete(self, table: str, rows: Iterable[Sequence]) -> Commit:
        with self.transaction() as tx:
            tx.delete(table, rows)
        return tx.result

    def _check_usable(self) -> None:
        if self.failed:
            raise IvmError(f"database stopped after an error: {self.failed}")

    def _check(self, t: Table, delta: ZSet) -> dict[tuple, tuple | None]:
        """Validate a table change; returns the updates for the key index."""
        updates: dict[tuple, tuple | None] = {}
        for row, w in delta.items():
            if t.rows.get(row, 0) + w < 0:
                raise ConstraintError(f"delete of a row that is not in {t.name}: {row}")
            if t.key and w < 0:
                updates.setdefault(tuple(row[i] for i in t.key), None)
        if t.key:
            for row, w in delta.items():
                if w <= 0:
                    continue
                k = tuple(row[i] for i in t.key)
                taken = updates[k] if k in updates else t.by_key.get(k)
                if w > 1 or taken is not None:
                    raise ConstraintError(f"duplicate key {k} in {t.name}")
                updates[k] = row
        return updates

    def apply(self, deltas: dict[str, ZSet]) -> Commit:
        """Apply table changes atomically and bring every view up to date."""
        self._check_usable()
        deltas = {n: d for n, d in deltas.items() if d}
        keys = {n: self._check(self.tables[n], d) for n, d in deltas.items()}
        start = time.perf_counter()
        try:
            outputs = self.circuit.step(deltas)
        except Exception as e:
            # Operators may have absorbed part of the change, so state is unusable.
            self.failed = str(e)
            raise
        changes = {}
        for name, view in self.views.items():
            change = outputs.get(view.plan)
            if change:
                add_into(view.rows, change)
                changes[name] = change
        seconds = time.perf_counter() - start
        for n, delta in deltas.items():
            t = self.tables[n]
            add_into(t.rows, delta)
            for k, row in keys[n].items():
                if row is None:
                    t.by_key.pop(k, None)
                else:
                    t.by_key[k] = row
        for name, change in changes.items():
            view = self.views[name]
            if view.listeners:
                types = [c[0] for c in view.plan.columns]
                rows = [(tuple(map(ty.decode, types, r)), w) for r, w in change.items()]
                for listener in view.listeners:
                    listener(rows)
        return Commit(changes, seconds)

    def subscribe(self, view: str, listener: Callable) -> Callable[[], None]:
        """Call ``listener`` with ``[(row, weight), ...]`` after each change to a view."""
        listeners = self.view(view).listeners
        listeners.append(listener)
        return lambda: listeners.remove(listener)

    # -- reading ------------------------------------------------------------

    @staticmethod
    def _present(rows: ZSet, columns, order) -> list[tuple]:
        types = [c[0] for c in columns]
        ordered = sorted(rows, key=sort_key(columns, order))
        return [tuple(map(ty.decode, types, r)) for r in ordered for _ in range(rows[r])]

    def read(self, view: str) -> list[tuple]:
        """Current contents of a view, in its ORDER BY order."""
        self._check_usable()
        v = self.view(view)
        return self._present(v.rows, v.plan.columns, v.query.order)

    def evaluate(self, sql: str | exp.Expression) -> tuple[list[str], list[tuple]]:
        """Run a query once, from scratch, without maintaining it."""
        node = sqlglot.parse_one(sql, read="duckdb") if isinstance(sql, str) else sql
        query, plan = self._plan(node)
        rows = Circuit().add(plan, {n: t.rows for n, t in self.tables.items()})
        return query.names, self._present(rows, plan.columns, query.order)

    def explain(self, sql: str) -> str:
        if sql.strip().lower() in self.views:
            return p.describe(self.view(sql.strip()).plan)
        return p.describe(self._plan(sqlglot.parse_one(sql, read="duckdb"))[1])

    # -- SQL ----------------------------------------------------------------

    def execute(self, sql: str) -> list:
        """Run a script; returns one result per statement.

        Queries return ``(column names, rows)``, commits return ``Commit``, and
        everything else returns a short status string.
        """
        out = []
        for node in sqlglot.parse(sql, read="duckdb"):
            if node is not None:
                out.append(self._statement(node))
        return out

    def _statement(self, node: exp.Expression):
        match node:
            case exp.Create():
                return self._create(node)
            case exp.Drop():
                for t in node.args["tables"]:
                    (self.drop_view if node.kind == "VIEW" else self.drop_table)(t.name)
                return "dropped"
            case exp.Insert() | exp.Update() | exp.Delete():
                tx = self._open or self.transaction()
                {exp.Insert: self._insert, exp.Update: self._update, exp.Delete: self._delete}[
                    type(node)
                ](node, tx)
                return "queued" if self._open else self.apply(tx.deltas)
            case exp.Transaction():
                if self._open:
                    raise IvmError("already in a transaction")
                self._open = self.transaction()
                return "begin"
            case exp.Commit() | exp.Rollback():
                if not self._open:
                    raise IvmError("no transaction is open")
                tx, self._open = self._open, None
                return self.apply(tx.deltas) if isinstance(node, exp.Commit) else "rolled back"
            case exp.Command() if node.name.upper() == "EXPLAIN":
                return self.explain(node.expression.name.strip())
            case exp.Query():
                name = self._whole_view(node)
                if name:
                    return self.views[name].query.names, self.read(name)
                return self.evaluate(node)
        raise Unsupported(f"statement {node.sql()[:60]}")

    def _whole_view(self, node) -> str | None:
        """``SELECT * FROM view`` reads the maintained rows directly."""
        if not isinstance(node, exp.Select) or not node.is_star or len(node.expressions) > 1:
            return None
        used = {k for k, v in node.args.items() if v}
        source = node.args.get("from_")
        if used != {"expressions", "from_"} or not isinstance(source.this, exp.Table):
            return None
        name = source.this.name.lower()
        return name if name in self.views else None

    def _create(self, node: exp.Create) -> str:
        if node.kind == "VIEW":
            self.create_view(node.this.name, node.expression)
            return f"view {node.this.name}"
        if node.kind != "TABLE" or not isinstance(node.this, exp.Schema):
            raise Unsupported(f"CREATE {node.kind}")
        columns, key = [], []
        for c in node.this.expressions:
            if isinstance(c, exp.PrimaryKey):
                key = [k.name for k in c.expressions]
                continue
            if not isinstance(c, exp.ColumnDef):
                raise Unsupported(f"constraint {c.sql()}")
            kinds = [type(k.kind) for k in c.constraints]
            if exp.PrimaryKeyColumnConstraint in kinds:
                key = [c.name]
            nullable = exp.NotNullColumnConstraint not in kinds
            columns.append((c.name, ty.from_sqlglot(c.kind), nullable))
        self.create_table(node.this.this.name, columns, key)
        return f"table {node.this.this.name}"

    def _insert(self, node: exp.Insert, tx: Transaction) -> None:
        target, names = node.this, None
        if isinstance(target, exp.Schema):
            names = [c.name.lower() for c in target.expressions]
            target = target.this
        t = self.table(target.name)
        if isinstance(node.expression, exp.Values):
            binder = Binder(Scope())
            rows = []
            for item in node.expression.expressions:
                values = [binder.bind(e) for e in item.expressions]
                if any(v.op != "lit" for v in values):
                    raise Unsupported("INSERT values must be constants")
                rows.append([ty.decode(v.type, v.value) for v in values])
        else:
            rows = self.evaluate(node.expression)[1]
        if names is not None:
            slots = [names.index(c) if c in names else None for c in t.columns]
            unknown = set(names) - set(t.columns)
            if unknown:
                raise BindError(f"unknown columns {sorted(unknown)} in {t.name}")
            rows = [[None if i is None else r[i] for i in slots] for r in rows]
        tx.insert(t.name, rows)

    def _matching(self, t: Table, node, tx: Transaction) -> ZSet:
        where = node.args.get("where")
        rows = tx.contents(t)
        if where is None:
            return dict(rows)
        g = CodeGen()
        cond = Binder(self._table_scope(t)).boolean(where.this)
        src = f"def kernel(d):\n return {{r: w for r, w in d.items() if {g.condition([cond])}}}"
        return g.compile(src, "kernel")(rows)

    @staticmethod
    def _table_scope(t: Table) -> Scope:
        scope = Scope()
        scope.extend(t.name, t.columns, t.schema)
        return scope

    def _delete(self, node: exp.Delete, tx: Transaction) -> None:
        t = self.table(node.this.name)
        for row, w in self._matching(t, node, tx).items():
            tx._change(t, row, -w)

    def _update(self, node: exp.Update, tx: Transaction) -> None:
        t = self.table(node.this.name)
        binder, exprs = Binder(self._table_scope(t)), {}
        for item in node.expressions:
            i = t.columns.index(item.this.name.lower())
            e = binder.bind(item.expression)
            exprs[i] = e if e.type == t.types[i] else convert(e, t.types[i])
        g = CodeGen()
        cells = [g.gen(exprs[i]) if i in exprs else f"r[{i}]" for i in range(len(t.columns))]
        update = g.compile(f"def kernel(r):\n return ({', '.join(cells)},)", "kernel")
        for row, w in self._matching(t, node, tx).items():
            new = update(row)
            for v, nullable, c in zip(new, t.nullable, t.columns, strict=True):
                if v is None and not nullable:
                    raise ConstraintError(f"{t.name}.{c} cannot be NULL")
            tx._change(t, row, -w)
            tx._change(t, new, w)
