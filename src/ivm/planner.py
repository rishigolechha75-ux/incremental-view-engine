"""SQL SELECT -> relational plan.

The interesting work here is removing subqueries. The circuit only knows joins,
aggregates and set operations, so EXISTS, IN and scalar subqueries (correlated
or not) are rewritten into those. Outer joins are built the same way:

    semi(L, R)  = L joined with distinct(matching keys)
    anti(L, R)  = L - semi(L, R)
    L LEFT JOIN R = (L JOIN R) + anti(L, R) padded with NULLs

Each piece is an operator with a known delta rule, so incremental outer joins
and NOT EXISTS need no special operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sqlglot import exp

from . import expr as x
from . import plan as p
from .binder import AggregateBinder, Binder, Scope, split_and
from .errors import BindError, Unsupported
from .expr import Expr
from .stats import Estimator


class Catalog(Protocol):
    def relation(self, name: str) -> tuple[p.Node, list[str]] | None:
        """Plan and column names for a table or view, or None."""


@dataclass
class Query:
    """A planned query: its plan, output names, and presentation order."""

    plan: p.Node
    names: list[str]
    order: tuple[tuple[int, bool, bool], ...] = ()


def project(node: p.Node, exprs, preds=()) -> p.Node:
    return p.Map(node, tuple(preds), tuple(exprs))


def shift(e: Expr, by: int) -> Expr:
    return x.rewrite(e, lambda c: c._replace(value=c.value + by) if c.op == "col" else None)


def as_nullable(e: Expr) -> Expr:
    return e._replace(nullable=True)


def split_join_condition(conds: list[Expr], nl: int):
    """Split conditions over left + right columns into hash keys and a residual."""
    lkeys, rkeys, rest = [], [], []
    for c in conds:
        if c.op == "eq":
            a, b = c.args
            ca, cb = x.columns(a), x.columns(b)
            if ca and cb:
                if min(cb) < nl <= max(cb) or min(ca) < nl <= max(ca):
                    rest.append(c)
                    continue
                if min(ca) >= nl > max(cb):
                    a, b = b, a
                    ca, cb = cb, ca
                if max(ca) < nl <= min(cb):
                    lkeys.append(a)
                    rkeys.append(shift(b, -nl))
                    continue
        rest.append(c)
    return tuple(lkeys), tuple(rkeys), tuple(rest)


def join(left: p.Node, right: p.Node, conds: list[Expr], exprs=None) -> p.Join:
    nl = len(left.columns)
    lkeys, rkeys, rest = split_join_condition(conds, nl)
    if exprs is None:
        exprs = left.cols() + tuple(shift(c, nl) for c in right.cols())
    return p.Join(left, right, lkeys, rkeys, rest, tuple(exprs))


def matched_rows(left: p.Node, right: p.Node, conds: list[Expr]) -> p.Node:
    """Rows of ``left`` (with their multiplicity) that have a match in ``right``."""
    nl = len(left.columns)
    lkeys, rkeys, rest = split_join_condition(conds, nl)
    if not rest:
        keys = p.Distinct(project(right, rkeys))
        return p.Join(left, keys, lkeys, keys.cols(), (), left.cols())
    # With a residual condition the match depends on the whole left row.
    hits = p.Distinct(p.Join(left, right, lkeys, rkeys, rest, left.cols()))
    return p.Join(left, hits, left.cols(), hits.cols(), (), left.cols(), null_safe=True)


def anti_join(left: p.Node, right: p.Node, conds: list[Expr]) -> p.Node:
    return p.Combine((left, matched_rows(left, right, conds)), (1, -1))


def null_row(columns) -> list[Expr]:
    return [x.lit(None, t) for t, _ in columns]


class Planner:
    def __init__(self, catalog: Catalog, estimator: Estimator):
        self.catalog = catalog
        self.est = estimator
        self._names = 0

    # -- queries ------------------------------------------------------------

    def query(self, node: exp.Expression, outer: Scope | None = None, ctes=None) -> Query:
        return self._query(node, outer, dict(ctes or {}))

    def _query(self, node, outer: Scope | None, ctes: dict[str, Query]) -> Query:
        if isinstance(node, exp.Subquery | exp.Paren):
            node = node.this
        with_ = node.args.get("with_")
        if with_ is not None:
            for cte in with_.expressions:
                name = cte.alias.lower()
                body = self._cte(name, cte, bool(with_.args.get("recursive")), ctes)
                ctes = {**ctes, name: body}
        if isinstance(node, exp.SetOperation):
            q = self._set_operation(node, outer, ctes)
            order = [self._output_order(o, q) for o in self._order_nodes(node)]
        elif isinstance(node, exp.Select):
            q, order = self._select(node, outer, ctes)
        else:
            raise Unsupported(f"query form {type(node).__name__}")
        return self._limit(node, q, order)

    def _cte(self, name: str, cte: exp.CTE, recursive: bool, ctes) -> Query:
        body = cte.this
        refers = any(t.name.lower() == name for t in body.find_all(exp.Table))
        if recursive and refers:
            if type(body) is not exp.Union:
                raise Unsupported("recursive CTE must be <base> UNION [ALL] <step>")
            q = self._recursive(name, body, self._alias_names(cte), ctes)
        else:
            q = self._query(body, None, ctes)
        return self._rename(q, cte)

    @staticmethod
    def _alias_names(node) -> list[str]:
        alias = node.args.get("alias")
        return [c.name.lower() for c in alias.args.get("columns") or []] if alias else []

    def _rename(self, q: Query, node) -> Query:
        names = self._alias_names(node)
        if not names:
            return q
        if len(names) != len(q.names):
            raise BindError(f"{len(names)} column names for {len(q.names)} columns")
        return Query(q.plan, names, q.order)

    def _recursive(self, name: str, node: exp.Union, names: list[str], ctes) -> Query:
        base = self._query(node.this, None, ctes)
        names = names or base.names
        self._names += 1
        tag = f"{name}/{node.sql()}"  # same definition -> same tag -> shared operator
        columns = base.plan.columns
        for _ in range(3):  # types can widen once, then nullability can only grow
            ref = Query(p.RecRef(tag, columns), names)
            step = self._query(node.expression, None, {**ctes, name: ref})
            merged = self._merge_columns(columns, step.plan.columns)
            if merged == columns:
                break
            columns = merged
        else:
            raise BindError(f"cannot settle the column types of recursive query {name}")
        base_plan = self._coerce(base.plan, columns)
        step_plan = self._coerce(step.plan, columns)
        dedup = bool(node.args.get("distinct"))
        return Query(p.Recurse(tag, base_plan, step_plan, dedup, columns), names)

    @staticmethod
    def _merge_columns(a, b) -> tuple[p.Column, ...]:
        if len(a) != len(b):
            raise BindError(f"set operation on {len(a)} and {len(b)} columns")
        return tuple((x.unify(s, t), m or n) for (s, m), (t, n) in zip(a, b, strict=True))

    @staticmethod
    def _coerce(node: p.Node, columns) -> p.Node:
        if [t for t, _ in node.columns] == [t for t, _ in columns]:
            return node
        types = [t for t, _ in columns]
        return project(node, [x.convert(c, t) for c, t in zip(node.cols(), types, strict=True)])

    def _set_operation(self, node, outer, ctes) -> Query:
        a, b = self._query(node.this, outer, ctes), self._query(node.expression, outer, ctes)
        columns = self._merge_columns(a.plan.columns, b.plan.columns)
        left, right = self._coerce(a.plan, columns), self._coerce(b.plan, columns)
        if isinstance(node, exp.Union):
            plan: p.Node = p.Combine((left, right), (1, 1))
            return Query(p.Distinct(plan) if node.args.get("distinct") else plan, a.names)
        if not node.args.get("distinct"):
            raise Unsupported("EXCEPT ALL and INTERSECT ALL")
        left, right = p.Distinct(left), p.Distinct(right)
        both = p.Join(left, right, left.cols(), right.cols(), (), left.cols(), null_safe=True)
        if isinstance(node, exp.Intersect):
            return Query(both, a.names)
        return Query(p.Combine((left, both), (1, -1)), a.names)

    # -- ORDER BY / LIMIT ---------------------------------------------------

    @staticmethod
    def _order_nodes(node) -> list[exp.Ordered]:
        order = node.args.get("order")
        return order.expressions if order else []

    @staticmethod
    def _output_order(o: exp.Ordered, q: Query):
        """ORDER BY <output name> or <position>; None if it is neither."""
        target, i = o.this, None
        if isinstance(target, exp.Literal) and not target.is_string:
            i = int(target.this) - 1
            if not 0 <= i < len(q.names):
                raise BindError(f"ORDER BY position {i + 1} is out of range")
        elif isinstance(target, exp.Column) and not target.table:
            name = target.name.lower()
            i = q.names.index(name) if name in q.names else None
        return None if i is None else (i, bool(o.args.get("desc")), bool(o.args.get("nulls_first")))

    @staticmethod
    def _constant(node, default: int | None) -> int | None:
        if node is None:
            return default
        if not isinstance(node.expression, exp.Literal):
            raise Unsupported("LIMIT that is not a constant")
        return int(node.expression.this)

    def _limit(self, node, q: Query, order) -> Query:
        limit = self._constant(node.args.get("limit"), None)
        offset = self._constant(node.args.get("offset"), 0)
        if None in order:
            raise Unsupported("ORDER BY must use output columns here")
        width = len(q.names)
        if limit is None:
            if offset:
                raise Unsupported("OFFSET without LIMIT")
            plan = q.plan
            if len(plan.columns) > width:  # hidden sort columns
                plan = project(plan, plan.cols()[:width])
            return Query(plan, q.names, tuple(o for o in order if o[0] < width))
        plan = p.TopK(q.plan, tuple(order), limit, offset)
        if len(plan.columns) > width:
            return Query(project(plan, plan.cols()[:width]), q.names)
        return Query(plan, q.names, tuple(order))

    # -- SELECT -------------------------------------------------------------

    def _select(self, node: exp.Select, outer, ctes) -> tuple[Query, list]:
        for clause in ("windows", "qualify", "distribute", "laterals"):
            if node.args.get(clause):
                raise Unsupported(clause.upper())
        plan, scope, correlated = self._from_where(node, outer, ctes)
        if correlated:
            raise Unsupported("correlated subquery in this position")
        return self._project(node, plan, scope, ctes)

    def _project(self, node: exp.Select, plan: p.Node, scope: Scope, ctes) -> tuple[Query, list]:
        """Apply GROUP BY, HAVING, the select list, and DISTINCT."""
        select = self._expand_stars(node.expressions, scope)
        order_nodes = self._order_nodes(node)
        aliases = {s.alias.lower(): s.this for s in select if isinstance(s, exp.Alias)}
        group, having = node.args.get("group"), node.args.get("having")
        binder = Binder(scope)
        grouped = bool(group or having) or any(
            self._has_aggregate(e) for e in [*select, *order_nodes]
        )
        if grouped:
            keys = self._group_keys(group, select, aliases, binder)
            agg = AggregateBinder(binder, keys)
            binder = agg.binder
            # First pass: find every aggregate, so the output row layout is final.
            sources = [*select, *(o.this for o in order_nodes), *([having.this] if having else [])]
            for e in sources:
                for call in e.find_all(exp.AggFunc):
                    if not self._inside_subquery(call, e):
                        target = call.parent if isinstance(call.parent, exp.Filter) else call
                        binder.bind(target)
            plan = p.Aggregate(plan, tuple(keys), tuple(agg.aggs))
            if having:
                conds = split_and(having.this)
                plan = self._attach_scalars(plan, binder, conds, ctes, scope)
                plan = project(plan, plan.cols(), [binder.boolean(c) for c in conds])
        plan = self._attach_scalars(plan, binder, select, ctes, scope)
        exprs = [binder.bind(e) for e in select]
        exprs = [x.lit(None, x.INT) if e.type.kind == "null" else e for e in exprs]
        names = [self._name(e, i) for i, e in enumerate(select)]
        q = Query(plan, names)

        order, hidden = [], []
        for o in order_nodes:
            slot = self._output_order(o, q)
            if slot is None:
                e = binder.bind(o.this)
                if e not in exprs + hidden:
                    hidden.append(e)
                i = (exprs + hidden).index(e)
                slot = (i, bool(o.args.get("desc")), bool(o.args.get("nulls_first")))
            order.append(slot)
        q.plan = project(plan, exprs + hidden)
        if node.args.get("distinct"):
            if hidden:
                raise BindError("ORDER BY of SELECT DISTINCT must use selected columns")
            q.plan = p.Distinct(q.plan)
        return q, order

    @staticmethod
    def _inside_subquery(node, root) -> bool:
        while node is not root:
            node = node.parent
            if isinstance(node, exp.Select) and node is not root:
                return True
        return False

    def _has_aggregate(self, e) -> bool:
        return any(not self._inside_subquery(a, e) for a in e.find_all(exp.AggFunc))

    @staticmethod
    def _name(e, i: int) -> str:
        return (e.alias_or_name or f"col{i}").lower()

    @staticmethod
    def _expand_stars(items, scope: Scope) -> list[exp.Expression]:
        out = []
        for e in items:
            star = isinstance(e, exp.Star)
            if star or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
                table = "" if star else e.table.lower()
                found = [exp.column(n, table=t) for t, n in scope.names if table in ("", t)]
                if not found:
                    raise BindError(f"nothing to expand for {e.sql()}")
                out += found
            else:
                out.append(e)
        return out

    @staticmethod
    def _group_keys(group, select, aliases, binder: Binder) -> list[Expr]:
        keys: list[Expr] = []
        if group and any(group.args.get(k) for k in ("rollup", "cube", "grouping_sets", "all")):
            raise Unsupported("ROLLUP, CUBE and GROUPING SETS")
        for g in group.expressions if group else []:
            if isinstance(g, exp.Literal) and not g.is_string:
                g = select[int(g.this) - 1]
            elif isinstance(g, exp.Column) and not g.table:
                name = g.name.lower()
                if binder.scope.find("", name) is None and name in aliases:
                    g = aliases[name]
            e = binder.bind(g)
            if e not in keys:
                keys.append(e)
        return keys

    # -- FROM and WHERE -----------------------------------------------------

    def _relation(self, node, ctes) -> tuple[str, Query]:
        if isinstance(node, exp.Subquery):
            alias = node.alias.lower()
            if not alias:
                self._names += 1
                alias = f"_q{self._names}"
            return alias, self._rename(self._query(node.this, None, ctes), node)
        if not isinstance(node, exp.Table):
            raise Unsupported(f"{type(node).__name__} in FROM")
        name = node.name.lower()
        if name in ctes:
            q = ctes[name]
        else:
            found = self.catalog.relation(name)
            if found is None:
                raise BindError(f"unknown table {name}")
            q = Query(*found)
        return (node.alias or name).lower(), self._rename(q, node)

    def _from_where(self, node: exp.Select, outer, ctes):
        """Plan FROM and WHERE.

        Returns the plan, its scope (columns in textual order) and any WHERE
        conditions that mention the outer query, for the caller to use as join
        conditions.
        """
        scope = Scope(outer=outer)
        items = []  # (plan, first column, side, ON node)
        source = node.args.get("from_")
        if source is not None:
            joins = node.args.get("joins") or []
            sources = [(source.this, "", None)]
            for j in joins:
                kind = (j.side or "").upper()
                special = j.args.get("using") or j.args.get("method")
                if special or j.kind.upper() in ("SEMI", "ANTI"):
                    raise Unsupported(f"join form {j.sql()[:50]}")
                sources.append((j.this, kind, j.args.get("on")))
            for rel, kind, on in sources:
                alias, q = self._relation(rel, ctes)
                start = len(scope.columns)
                if kind in ("RIGHT", "FULL"):
                    scope.columns = [(t, True) for t, _ in scope.columns]
                cols = q.plan.columns
                if kind in ("LEFT", "FULL"):
                    cols = tuple((t, True) for t, _ in cols)
                scope.extend(alias, q.names, cols)
                items.append((q.plan, start, kind, on))

        where = node.args.get("where")
        plain, special = [], []
        for c in split_and(where.this if where else None):
            (special if c.find(exp.Select) else plain).append(c)
        binder = Binder(scope)
        bound = [f for c in plain for f in x.factor_or(binder.boolean(c))]
        conds = [c for e in bound for c in x.conjuncts(e)]
        correlated = [c for c in conds if x.contains(c, "outer")]
        conds = [c for c in conds if not x.contains(c, "outer")]

        plan, conds = self._joins(items, scope, binder, conds)
        if conds:
            plan = project(plan, plan.cols(), conds)
        for c in special:
            plan = self._subquery_condition(plan, scope, c, ctes)
        return plan, scope, correlated

    def _joins(self, items, scope: Scope, binder: Binder, where: list[Expr]):
        """Combine the FROM items; returns the plan and the WHERE conditions left over."""
        if not items:
            return p.Unit(), where
        group: list[tuple[p.Node, int]] = []
        conds: list[Expr] = []
        outer_later = [k for _, _, k, _ in items]
        for n, (plan, start, kind, on) in enumerate(items):
            on_conds = [
                c for a in split_and(on) for e in x.factor_or(binder.boolean(a))
                for c in x.conjuncts(e)
            ]  # fmt: skip
            if any(x.contains(c, "outer") for c in on_conds):
                raise Unsupported("correlated ON condition")
            if kind in ("", "INNER", "CROSS"):
                group.append((plan, start))
                conds += on_conds
                continue
            # WHERE conditions on the preserved side can run before a LEFT JOIN.
            if not any(k in ("RIGHT", "FULL") for k in outer_later[n:]):
                early = [c for c in where if x.columns(c) and max(x.columns(c)) < start]
                where = [c for c in where if c not in early]
                conds += early
            left = self._inner_group(group, conds, start)
            group, conds = [(self._outer_join(left, plan, kind, on_conds), 0)], []
        if not any(k in ("RIGHT", "FULL") for k in outer_later) or len(group) > 1:
            conds, where = conds + where, []
        return self._inner_group(group, conds, len(scope.columns)), where

    @staticmethod
    def _outer_join(left: p.Node, right: p.Node, kind: str, conds: list[Expr]) -> p.Node:
        nl = len(left.columns)
        if kind == "LEFT":
            # Conditions on the right side alone can filter it before the join.
            mine = [c for c in conds if x.columns(c) and min(x.columns(c)) >= nl]
            if mine:
                right = project(right, right.cols(), [shift(c, -nl) for c in mine])
                conds = [c for c in conds if c not in mine]
        parts: list[p.Node] = [join(left, right, conds)]
        if kind in ("LEFT", "FULL"):
            lonely = anti_join(left, right, conds)
            parts.append(project(lonely, [*lonely.cols(), *null_row(right.columns)]))
        if kind in ("RIGHT", "FULL"):
            nr = len(right.columns)
            swap = {i: i + nr for i in range(nl)} | {nl + i: i for i in range(nr)}
            lonely = anti_join(right, left, [x.remap(c, swap) for c in conds])
            parts.append(project(lonely, [*null_row(left.columns), *lonely.cols()]))
        return p.Combine(tuple(parts), (1,) * len(parts))

    def _inner_group(self, rels: list[tuple[p.Node, int]], conds: list[Expr], width: int):
        """Join relations that are connected only by inner joins, in a good order."""
        placed: list[tuple[p.Node, int, int]] = []  # plan, first column, end column
        pending = list(conds)
        for plan, start in rels:
            end = start + len(plan.columns)
            own = [c for c in pending if x.columns(c) and x.columns(c) <= set(range(start, end))]
            pending = [c for c in pending if c not in own]
            if own:
                plan = project(plan, plan.cols(), [shift(c, -start) for c in own])
            placed.append((plan, start, end))
        order = self.est.join_order(placed, pending)

        plan, start, end = placed[order[0]]
        where_is = {g: g - start for g in range(start, end)}  # global column -> position
        for i in order[1:]:
            right, start, end = placed[i]
            nl = len(plan.columns)
            where_is |= {g: nl + g - start for g in range(start, end)}
            ready = [c for c in pending if x.columns(c) <= where_is.keys()]
            pending = [c for c in pending if c not in ready]
            plan = join(plan, right, [x.remap(c, where_is) for c in ready])
        preds = [x.remap(c, where_is) for c in pending]
        return project(plan, [plan.col(where_is[g]) for g in range(width)], preds)

    # -- subqueries ---------------------------------------------------------

    def _subquery_condition(self, plan: p.Node, scope: Scope, node, ctes) -> p.Node:
        """Apply one WHERE condition that contains a subquery."""
        negated = False
        while isinstance(node, exp.Not | exp.Paren):
            negated ^= isinstance(node, exp.Not)
            node = node.this
        if isinstance(node, exp.Exists | exp.In):
            negated ^= bool(node.args.get("negate"))
        if isinstance(node, exp.Exists):
            right, conds = self._correlated(plan, scope, node.this, None, ctes)
            return (anti_join if negated else matched_rows)(plan, right, conds)
        if isinstance(node, exp.In) and node.args.get("query"):
            sub = node.args["query"]
            value = Binder(scope).bind(node.this)
            right, conds = self._correlated(plan, scope, sub, value, ctes)
            if not negated:
                return matched_rows(plan, right, conds)
            return self._not_in(plan, right, conds, value)
        width = len(plan.columns)
        binder = Binder(scope)
        extended = self._attach_scalars(plan, binder, [node], ctes, scope)
        cond = binder.boolean(node)
        return project(extended, extended.cols()[:width], [x.not_(cond) if negated else cond])

    def _correlated(self, left: p.Node, scope: Scope, sub, value: Expr | None, ctes):
        """Plan an EXISTS / IN subquery as the right side of a semi-join.

        Returns the subquery's rows and the conditions linking them to ``left``,
        expressed over left + right columns.
        """
        sub = sub.this if isinstance(sub, exp.Subquery) else sub
        nl = len(left.columns)

        def link(c: Expr) -> Expr:
            def fix(e):
                if e.op == "outer":
                    return x.col(e.value, e.type, e.nullable)
                return shift(e, nl) if e.op == "col" else None

            return x.rewrite(c, fix)

        simple = isinstance(sub, exp.Select) and not any(
            sub.args.get(k) for k in ("group", "having", "limit", "offset", "with_")
        )
        if simple and not any(self._has_aggregate(e) for e in sub.expressions):
            right, inner, correlated = self._from_where(sub, scope, ctes)
            conds = [link(c) for c in correlated]
            if value is not None:
                if len(self._expand_stars(sub.expressions, inner)) != 1:
                    raise BindError("IN subquery must return one column")
                item = Binder(inner).bind(self._expand_stars(sub.expressions, inner)[0])
                conds.append(x.compare("eq", value, link(item)))
            return right, conds
        q = self._query(sub, scope, ctes)
        if value is None:
            return q.plan, []
        if len(q.names) != 1:
            raise BindError("IN subquery must return one column")
        return q.plan, [x.compare("eq", value, shift(q.plan.col(0), nl))]

    @staticmethod
    def _not_in(plan: p.Node, right: p.Node, conds: list[Expr], value: Expr) -> p.Node:
        """NOT IN with SQL's NULL rule.

        ``v NOT IN S`` is true if S is empty, or if v is not NULL, S contains no
        NULL, and v is not in S.
        """
        nl = len(plan.columns)
        item = shift(conds[-1].args[1], -nl)
        if not value.nullable and not item.nullable:
            return anti_join(plan, right, conds)
        if len(conds) > 1:
            raise Unsupported("correlated NOT IN over nullable columns; use NOT EXISTS")
        counts = p.Aggregate(right, (), (p.Agg("count"), p.Agg("count", item)))
        total, non_null = counts.cols()
        zero = x.lit(0, x.INT)
        # Reduce the counts to two booleans, which rarely change, before joining
        # them to every row.
        flags = project(
            counts, [x.compare("eq", total, zero), x.compare("eq", total, non_null)]
        )
        empty, no_nulls = (shift(c, nl) for c in flags.cols())
        usable = x.logic("and", [no_nulls, x.not_(x.is_null(value))])
        kept = p.Join(plan, flags, (), (), (x.logic("or", [empty, usable]),), plan.cols())
        return anti_join(kept, right, conds)

    def _attach_scalars(self, plan: p.Node, binder: Binder, nodes, ctes, scope: Scope) -> p.Node:
        """Join each scalar subquery's value to ``plan`` as an extra column."""
        found = []
        for root in nodes:
            for s in root.find_all(exp.Subquery):
                if not self._inside_subquery(s, root) and not isinstance(s.parent, exp.In):
                    found.append(s)
        for s in found:
            sub = s.this
            if not (
                isinstance(sub, exp.Select)
                and len(sub.expressions) == 1
                and not sub.args.get("group")
                and self._has_aggregate(sub.expressions[0])
            ):
                raise Unsupported("scalar subquery that is not a single aggregate")
            plan, column = self._scalar(plan, sub, ctes, scope if binder.scope is scope else None)
            binder.special[id(s)] = column
        return plan

    def _scalar(self, plan: p.Node, sub: exp.Select, ctes, scope: Scope | None):
        nl = len(plan.columns)
        rows, inner, correlated = self._from_where(sub, scope, ctes)
        if not correlated:
            q, _ = self._project(sub, rows, inner, ctes)
            out = p.Join(plan, q.plan, (), (), (), (*plan.cols(), shift(q.plan.col(0), nl)))
            return out, out.col(nl)
        # Correlated: aggregate per correlation key, then LEFT JOIN on the key.
        if sub.args.get("having"):
            raise Unsupported("HAVING in a correlated scalar subquery")
        okeys, ikeys = [], []
        for c in correlated:
            a, b = c.args if c.op == "eq" else (None, None)
            if a is not None and x.contains(b, "outer"):
                a, b = b, a
            if a is None or x.columns(a) or x.contains(b, "outer"):
                raise Unsupported("scalar subquery correlated by something other than equality")
            fix = lambda e: x.col(e.value, e.type, e.nullable) if e.op == "outer" else None  # noqa: E731
            okeys.append(x.rewrite(a, fix))
            ikeys.append(b)
        agg = AggregateBinder(Binder(inner), ikeys)
        value = agg.binder.bind(sub.expressions[0])
        grouped = p.Aggregate(rows, tuple(ikeys), tuple(agg.aggs))
        nk = len(ikeys)
        # An outer row without a group sees an aggregate over no rows:
        # COUNT is 0 there, everything else is NULL.
        blanks = [x.lit(None, k.type) for k in ikeys] + [
            x.lit(0, x.INT) if a.fn == "count" else x.lit(None, a.column[0]) for a in agg.aggs
        ]
        default = x.substitute(value, tuple(blanks))
        side = project(grouped, [*grouped.cols()[:nk], value])
        conds = [
            x.compare("eq", o, shift(k, nl)) for o, k in zip(okeys, side.cols()[:nk], strict=True)
        ]
        hit = join(plan, side, conds, [*plan.cols(), as_nullable(shift(side.col(nk), nl))])
        miss = anti_join(plan, side, conds)
        padded = project(miss, [*miss.cols(), as_nullable(default)])
        out = p.Combine((hit, padded), (1, 1))
        return out, out.col(nl)
