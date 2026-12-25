"""Name resolution: turns sqlglot expression trees into typed ``Expr`` trees."""

from __future__ import annotations

import calendar
import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal

from sqlglot import exp

from . import expr as x
from .errors import BindError, Unsupported
from .expr import Expr
from .plan import Agg, Column
from .types import BOOL, DATE, FLOAT, INT, NULL, STR, dec, from_sqlglot


@dataclass
class Scope:
    """The columns visible to an expression, in row order, plus the enclosing scope."""

    names: list[tuple[str, str]] = field(default_factory=list)  # (table alias, column)
    columns: list[Column] = field(default_factory=list)
    outer: Scope | None = None

    def extend(self, alias: str, names: list[str], columns) -> None:
        if any(a == alias for a, _ in self.names):
            raise BindError(f"duplicate table name {alias}")
        self.names += [(alias, n) for n in names]
        self.columns += list(columns)

    def find(self, table: str, name: str) -> int | None:
        hits = [
            i for i, (t, n) in enumerate(self.names) if n == name and (not table or t == table)
        ]
        if len(hits) > 1:
            raise BindError(f"column {name} is ambiguous")
        return hits[0] if hits else None


_COMPARE = {exp.EQ: "eq", exp.NEQ: "ne", exp.LT: "lt", exp.LTE: "le", exp.GT: "gt", exp.GTE: "ge"}
_ARITH = {exp.Add: "add", exp.Sub: "sub", exp.Mul: "mul", exp.Div: "div"}
_FUNCS = {
    exp.Abs: "abs", exp.Upper: "upper", exp.Lower: "lower", exp.Length: "length",
    exp.Year: "year", exp.Month: "month", exp.Day: "day",
}  # fmt: skip
_AGGS = {exp.Count: "count", exp.Sum: "sum", exp.Avg: "avg", exp.Min: "min", exp.Max: "max"}


def split_and(node: exp.Expression | None) -> list[exp.Expression]:
    if node is None:
        return []
    if isinstance(node, exp.Paren):
        return split_and(node.this)
    if isinstance(node, exp.And):
        return split_and(node.this) + split_and(node.expression)
    return [node]


def shift_date(d: dt.date, amount: int, unit: str) -> dt.date:
    unit = unit.upper().rstrip("S")
    if unit in ("DAY", "WEEK"):
        return d + dt.timedelta(days=amount * (7 if unit == "WEEK" else 1))
    if unit not in ("MONTH", "YEAR"):
        raise Unsupported(f"interval unit {unit}")
    months = d.year * 12 + d.month - 1 + amount * (12 if unit == "YEAR" else 1)
    year, month = divmod(months, 12)
    return dt.date(year, month + 1, min(d.day, calendar.monthrange(year, month + 1)[1]))


class Binder:
    """Binds expressions in one scope.

    ``special`` maps AST nodes (scalar subqueries, by identity) to the column
    that already holds their value. ``hook`` is tried first on every node; the
    aggregation stage uses it to map group keys and aggregates to columns.
    """

    def __init__(self, scope: Scope, hook: Callable[[exp.Expression], Expr | None] | None = None):
        self.scope = scope
        self.special: dict[int, Expr] = {}
        self.hook = hook

    def bind(self, node: exp.Expression) -> Expr:
        if id(node) in self.special:
            return self.special[id(node)]
        if self.hook is not None:
            e = self.hook(node)
            if e is not None:
                return e
        e = self._bind(node)
        # sqlglot stores NOT LIKE (and possibly other predicates) as a flag.
        return x.not_(e) if node.args.get("negate") else e

    def boolean(self, node: exp.Expression) -> Expr:
        e = self.bind(node)
        if e.type.kind not in ("bool", "null"):
            raise BindError(f"{node.sql()} is not a condition")
        return e

    def _column(self, node: exp.Column) -> Expr:
        table, name = node.table.lower(), node.name.lower()
        i = self.scope.find(table, name)
        if i is not None:
            return x.col(i, *self.scope.columns[i])
        scope, depth = self.scope.outer, 1
        while scope is not None:
            i = scope.find(table, name)
            if i is not None:
                if depth > 1:
                    raise Unsupported("correlation across more than one query level")
                return Expr("outer", (), i, *scope.columns[i])
            scope, depth = scope.outer, depth + 1
        raise BindError(f"unknown column {node.sql()}")

    @staticmethod
    def _literal(node: exp.Literal) -> Expr:
        if node.is_string:
            return x.lit(node.this, STR)
        text = node.this
        if "e" in text.lower():
            return x.lit(float(text), FLOAT)
        if "." in text:
            scale = len(text.split(".")[1])
            return x.lit(int(Decimal(text).scaleb(scale)), dec(scale))
        return x.lit(int(text), INT)

    def _date_shift(self, node) -> Expr | None:
        """``date + INTERVAL`` on a constant date is folded at plan time."""
        if not isinstance(node.expression, exp.Interval):
            return None
        base, iv = self.bind(node.this), node.expression
        if base.op != "lit" or base.type != DATE:
            raise Unsupported("interval arithmetic on a column")
        amount = int(iv.this.name) * (-1 if isinstance(node, exp.Sub) else 1)
        return x.lit(shift_date(base.value, amount, iv.args["unit"].name), DATE)

    def _bind(self, node: exp.Expression) -> Expr:
        b, kind = self.bind, type(node)
        if kind is exp.Column:
            return self._column(node)
        if kind is exp.Literal:
            return self._literal(node)
        if kind in (exp.Paren, exp.Alias):
            return b(node.this)
        if kind is exp.Null:
            return x.lit(None, NULL)
        if kind is exp.Boolean:
            return x.lit(bool(node.this), BOOL)
        if kind in _COMPARE:
            return x.compare(_COMPARE[kind], b(node.this), b(node.expression))
        if kind in (exp.Add, exp.Sub):
            shifted = self._date_shift(node)
            if shifted is not None:
                return shifted
        if kind in _ARITH:
            return x.arith(_ARITH[kind], b(node.this), b(node.expression))
        if kind is exp.Neg:
            return x.neg(b(node.this))
        if kind in (exp.And, exp.Or):
            args = [self.boolean(node.this), self.boolean(node.expression)]
            return x.logic("and" if kind is exp.And else "or", args)
        if kind is exp.Not:
            return x.not_(self.boolean(node.this))
        if kind is exp.Is:
            if isinstance(node.expression, exp.Null):
                return x.is_null(b(node.this))
            raise Unsupported(node.sql())
        if kind is exp.Between:
            v = b(node.this)
            low = x.compare("ge", v, b(node.args["low"]))
            return x.logic("and", [low, x.compare("le", v, b(node.args["high"]))])
        if kind is exp.In and node.expressions:
            return x.in_list(b(node.this), [b(i) for i in node.expressions])
        if kind is exp.Like:
            pattern = b(node.expression)
            if pattern.op != "lit":
                raise Unsupported("LIKE with a pattern that is not a constant")
            return x.like(b(node.this), pattern.value)
        if kind is exp.Case:
            return self._case(node)
        if kind is exp.Coalesce:
            return x.coalesce([b(node.this), *map(b, node.expressions)])
        if kind is exp.Cast:
            return x.cast(b(node.this), from_sqlglot(node.args["to"]))
        if kind is exp.Extract:
            name = node.this.name.lower()
            if name not in ("year", "month", "day"):
                raise Unsupported(f"EXTRACT({name})")
            return self._date_part(name, node.expression)
        if kind in (exp.Year, exp.Month, exp.Day):
            return self._date_part(_FUNCS[kind], node.this)
        if kind in _FUNCS:
            return x.func(_FUNCS[kind], [b(node.this)])
        if kind is exp.Substring:
            args = [node.this, node.args.get("start"), node.args.get("length")]
            if not all(a is None or isinstance(a, exp.Literal) for a in args[1:]):
                raise Unsupported("SUBSTRING with bounds that are not constants")
            if int(args[1].name) < 1:
                raise Unsupported("SUBSTRING starting before 1")
            return x.func("substr", [b(a) for a in args if a is not None])
        if kind is exp.DPipe:
            args = [x.cast(b(a), STR) for a in (node.this, node.expression)]
            return x.func("concat", args)
        if kind in (exp.Subquery, exp.Select, exp.Exists, exp.In):
            raise Unsupported(f"subquery in this position: {node.sql()[:60]}")
        if kind in _AGGS:
            raise BindError(f"aggregate not allowed here: {node.sql()}")
        raise Unsupported(f"{kind.__name__} in {node.sql()[:60]}")

    def _date_part(self, name: str, arg) -> Expr:
        e = self.bind(arg)
        if e.type != DATE:
            raise BindError(f"{name} needs a date, got {e.type}")
        return x.func(name, [e])

    def _case(self, node: exp.Case) -> Expr:
        subject = self.bind(node.this) if node.this else None
        branches = []
        for branch in node.args["ifs"]:
            if subject is None:
                cond = self.boolean(branch.this)
            else:
                cond = x.compare("eq", subject, self.bind(branch.this))
            branches.append((cond, self.bind(branch.args["true"])))
        default = node.args.get("default")
        return x.case(branches, self.bind(default) if default else x.lit(None, NULL))


class AggregateBinder:
    """Binds SELECT, HAVING and ORDER BY of a grouped query to its output row.

    The aggregate's output is ``[keys..., aggregates...]``. A sub-expression
    equal to a group key becomes that key's column; an aggregate call is
    registered (once) and becomes its column.
    """

    def __init__(self, inner: Binder, keys: list[Expr]):
        self.inner, self.keys = inner, keys
        self.aggs: list[Agg] = []
        self.binder = Binder(Scope(outer=inner.scope.outer), self._hook)

    def _hook(self, node: exp.Expression) -> Expr | None:
        if type(node) in _AGGS or isinstance(node, exp.Filter):
            return self._aggregate(node)
        if self.keys and not node.find(exp.AggFunc):
            try:
                e = self.inner.bind(node)
            except (BindError, Unsupported):
                return None
            if e in self.keys:
                i = self.keys.index(e)
                return x.col(i, self.keys[i].type, self.keys[i].nullable)
        if isinstance(node, exp.Column) and self.inner.scope.find(
            node.table.lower(), node.name.lower()
        ) is not None:
            raise BindError(f"{node.sql()} must be in GROUP BY or inside an aggregate")
        return None

    def _aggregate(self, node: exp.Expression) -> Expr:
        condition = None
        if isinstance(node, exp.Filter):
            condition = self.inner.boolean(node.expression.this)
            node = node.this
        if type(node) not in _AGGS:
            raise Unsupported(node.sql())
        fn, arg, distinct = _AGGS[type(node)], node.this, False
        if isinstance(arg, exp.Distinct):
            if len(arg.expressions) != 1:
                raise Unsupported("COUNT(DISTINCT a, b)")
            arg, distinct = arg.expressions[0], True
        e = None if isinstance(arg, exp.Star) or arg is None else self.inner.bind(arg)
        if condition is not None:
            one = x.lit(1, INT)
            e = x.case([(condition, one if e is None else e)], x.lit(None, NULL))
        if fn in ("sum", "avg") and e.type.kind not in ("int", "dec", "float"):
            raise BindError(f"{fn} of {e.type}")
        if fn == "count" and e is not None and not e.nullable and not distinct:
            e = None  # COUNT(x) of a non-null x is COUNT(*)
        agg = Agg(fn, e, distinct and fn not in ("min", "max"))
        if agg not in self.aggs:
            self.aggs.append(agg)
        t, nullable = agg.column
        if nullable and self.keys and not agg.arg.nullable:
            nullable = False
        return x.col(len(self.keys) + self.aggs.index(agg), t, nullable)
