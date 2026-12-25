"""Typed scalar expressions and their compilation to Python source.

The planner lowers SQL expressions to ``Expr`` trees. Operators then ask for
Python source text and splice it into generated loops, so evaluating
``l_price * (1 - l_discount)`` costs a few bytecodes per row rather than a walk
over an object tree.

SQL's three-valued logic is handled here: an expression that can be NULL is
marked ``nullable`` and gets None checks; one that cannot gets none.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from functools import cache
from typing import NamedTuple

from .errors import BindError, Unsupported
from .types import BOOL, DATE, FLOAT, INT, NULL, STR, Type, dec, unify


class Expr(NamedTuple):
    op: str
    args: tuple = ()
    value: object = None
    type: Type = NULL
    nullable: bool = True

    def __str__(self) -> str:
        if self.op == "col":
            return f"#{self.value}"
        if self.op == "outer":
            return f"outer#{self.value}"
        if self.op == "lit":
            return str(self.value) if self.type.kind == "date" else repr(self.value)
        extra = "" if self.value is None else f"[{self.value}]"
        return f"{self.op}{extra}({', '.join(map(str, self.args))})"


# --- constructors ----------------------------------------------------------


def col(i: int, t: Type, nullable: bool) -> Expr:
    return Expr("col", (), i, t, nullable)


def lit(value, t: Type) -> Expr:
    return Expr("lit", (), value, t, value is None)


TRUE, FALSE = lit(True, BOOL), lit(False, BOOL)


def _any_null(args) -> bool:
    return any(a.nullable for a in args)


def convert(e: Expr, t: Type) -> Expr:
    """Implicit conversion of ``e`` to ``t`` (numeric widening or typing a NULL)."""
    if e.type == t:
        return e
    if e.type.kind == "null":
        return lit(None, t)
    src, dst = e.type, t
    if dst.kind == "float" and src.kind in ("int", "dec"):
        if e.op == "lit":
            return lit(e.value / 10**src.scale, FLOAT)
        return Expr("tofloat", (e,), src.scale, FLOAT, e.nullable)
    if dst.kind == "dec" and src.kind in ("int", "dec") and dst.scale >= src.scale:
        factor = 10 ** (dst.scale - src.scale)
        if e.op == "lit":
            return lit(e.value * factor, dst)
        if factor == 1:
            return e._replace(type=dst)
        return Expr("scale", (e,), factor, dst, e.nullable)
    raise BindError(f"cannot convert {src} to {dst}")


def compare(op: str, a: Expr, b: Expr) -> Expr:
    if {a.type.kind, b.type.kind} == {"date", "str"}:
        a, b = (cast(x, DATE) if x.type.kind == "str" else x for x in (a, b))
    t = unify(a.type, b.type)
    a, b = convert(a, t), convert(b, t)
    return Expr(op, (a, b), None, BOOL, _any_null((a, b)))


def arith(op: str, a: Expr, b: Expr) -> Expr:
    for x in (a, b):
        if x.type.kind not in ("int", "dec", "float", "null"):
            raise Unsupported(f"arithmetic on {x.type}")
    if op == "div":
        a, b = convert(a, FLOAT), convert(b, FLOAT)
        nonzero = b.op == "lit" and b.value
        return Expr("div", (a, b), None, FLOAT, _any_null((a, b)) or not nonzero)
    if op == "mul" and {a.type.kind, b.type.kind} <= {"int", "dec"}:
        scale = a.type.scale + b.type.scale
        t = dec(scale) if "dec" in (a.type.kind, b.type.kind) else INT
    else:
        t = unify(a.type, b.type)
        a, b = convert(a, t), convert(b, t)
    return Expr(op, (a, b), None, t, _any_null((a, b)))


def neg(a: Expr) -> Expr:
    if a.op == "lit" and a.value is not None:
        return lit(-a.value, a.type)
    return Expr("neg", (a,), None, a.type, a.nullable)


def logic(op: str, args: list[Expr]) -> Expr:
    flat: list[Expr] = []
    for a in args:
        flat.extend(a.args if a.op == op else (a,))
    if len(flat) == 1:
        return flat[0]
    return Expr(op, tuple(flat), None, BOOL, _any_null(flat))


def not_(a: Expr) -> Expr:
    return Expr("not", (a,), None, BOOL, a.nullable)


def is_null(a: Expr) -> Expr:
    return Expr("isnull", (a,), None, BOOL, False)


def case(branches: list[tuple[Expr, Expr]], default: Expr) -> Expr:
    t = default.type
    for _, v in branches:
        t = unify(t, v.type)
    args: list[Expr] = []
    for c, v in branches:
        args += [c, convert(v, t)]
    args.append(convert(default, t))
    return Expr("case", tuple(args), None, t, any(v.nullable for v in [*args[1::2], args[-1]]))


def coalesce(args: list[Expr]) -> Expr:
    t = NULL
    for a in args:
        t = unify(t, a.type)
    args = [convert(a, t) for a in args]
    return Expr("coalesce", tuple(args), None, t, all(a.nullable for a in args))


def in_list(a: Expr, items: list[Expr]) -> Expr:
    """``a IN (constants)``; a NULL in the list turns "no match" into NULL."""
    t = a.type
    for i in items:
        if i.op != "lit":
            return logic("or", [compare("eq", a, i) for i in items])
        t = unify(t, i.type)
    a = convert(a, t)
    values = [convert(i, t).value for i in items]
    has_null = None in values
    members = frozenset(v for v in values if v is not None)
    return Expr("in", (a,), (members, has_null), BOOL, a.nullable or has_null)


def like(a: Expr, pattern: str) -> Expr:
    if a.type.kind not in ("str", "null"):
        raise BindError(f"LIKE needs text, got {a.type}")
    return Expr("like", (a,), pattern, BOOL, a.nullable)


FUNCTIONS = {"upper": STR, "lower": STR, "length": INT, "year": INT, "month": INT, "day": INT}


def func(name: str, args: list[Expr]) -> Expr:
    if name == "abs":
        return Expr("abs", tuple(args), None, args[0].type, args[0].nullable)
    if name in ("substr", "concat"):
        return Expr(name, tuple(args), None, STR, _any_null(args))
    return Expr(name, tuple(args), None, FUNCTIONS[name], _any_null(args))


def cast(e: Expr, t: Type) -> Expr:
    src = e.type
    if src == t:
        return e
    if src.kind == "str" and t.kind == "date" and e.op == "lit":
        try:
            return lit(dt.date.fromisoformat(e.value), DATE)
        except ValueError:
            raise BindError(f"bad date literal {e.value!r}") from None
    if src.kind == "int" and t.kind == "str":
        return Expr("tostr", (e,), None, STR, e.nullable)
    return convert(e, t)


# --- tree helpers ----------------------------------------------------------


def columns(e: Expr) -> set[int]:
    if e.op == "col":
        return {e.value}
    out: set[int] = set()
    for a in e.args:
        out |= columns(a)
    return out


def contains(e: Expr, op: str) -> bool:
    return e.op == op or any(contains(a, op) for a in e.args)


def rewrite(e: Expr, fn: Callable[[Expr], Expr | None]) -> Expr:
    """Replace every subtree for which ``fn`` returns a new expression."""
    r = fn(e)
    if r is not None:
        return r
    if not e.args:
        return e
    return e._replace(args=tuple(rewrite(a, fn) for a in e.args))


def substitute(e: Expr, exprs: tuple[Expr, ...]) -> Expr:
    """Replace column i by ``exprs[i]`` (used to fuse stacked projections)."""
    return rewrite(e, lambda x: exprs[x.value] if x.op == "col" else None)


def remap(e: Expr, mapping: dict[int, int]) -> Expr:
    return rewrite(e, lambda x: x._replace(value=mapping[x.value]) if x.op == "col" else None)


def conjuncts(e: Expr) -> list[Expr]:
    return list(e.args) if e.op == "and" else [e]


def factor_or(e: Expr) -> list[Expr]:
    """Pull conjuncts shared by every branch of an OR out in front of it.

    (k = x AND p) OR (k = x AND q)  becomes  k = x  AND  (p OR q)
    which exposes ``k = x`` as a join key (TPC-H Q19 needs this).
    """
    if e.op != "or":
        return [e]
    branches = [conjuncts(b) for b in e.args]
    common = [c for c in branches[0] if all(c in b for b in branches[1:])]
    if not common:
        return [e]
    rest = [[c for c in b if c not in common] for b in branches]
    if any(not b for b in rest):
        return common
    return [*common, logic("or", [logic("and", b) for b in rest])]


# --- runtime helpers used by generated code --------------------------------


def _and3(*args):
    if any(a is False for a in args):
        return False
    return None if any(a is None for a in args) else True


def _or3(*args):
    if any(a is True for a in args):
        return True
    return None if any(a is None for a in args) else False


def _coalesce(*args):
    return next((a for a in args if a is not None), None)


def _in3(value, members, has_null):
    return True if value in members else (None if has_null else False)


@cache
def like_regex(pattern: str):
    body = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in pattern)
    return re.compile(body, re.DOTALL).fullmatch


RUNTIME = {
    "_and3": _and3, "_or3": _or3, "_coalesce": _coalesce, "_in3": _in3, "like_regex": like_regex,
}  # fmt: skip

_BINARY = {
    "add": "+", "sub": "-", "mul": "*",
    "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
}  # fmt: skip
_UNARY = {
    "neg": "(-{})", "not": "(not {})", "abs": "abs({})", "tostr": "str({})",
    "upper": "{}.upper()", "lower": "{}.lower()", "length": "len({})",
    "year": "{}.year", "month": "{}.month", "day": "{}.day",
}  # fmt: skip


class CodeGen:
    """Turns expressions into source text, collecting the constants they need."""

    def __init__(self) -> None:
        self.env: dict[str, object] = dict(RUNTIME)
        self._n = 0

    def const(self, value) -> str:
        self._n += 1
        name = f"c{self._n}"
        self.env[name] = value
        return name

    def _temp(self) -> str:
        self._n += 1
        return f"t{self._n}"

    def _strict(self, args, build: Callable[..., str]) -> str:
        """Code for an operation that returns NULL when any argument is NULL."""
        checks, names = [], []
        for a in args:
            src = self.gen(a)
            if a.nullable:
                t = self._temp()
                checks.append(f"({t} := {src}) is None")
                names.append(t)
            else:
                names.append(src)
        body = build(*names)
        return f"(None if {' or '.join(checks)} else {body})" if checks else body

    column: Callable[[int], str] = staticmethod(lambda i: f"r[{i}]")

    def gen(self, e: Expr) -> str:
        op, args = e.op, e.args
        if op == "col":
            return self.column(e.value)
        if op == "lit":
            if e.value is None or e.type.kind in ("int", "dec", "bool"):
                return f"({e.value!r})"
            return self.const(e.value)
        if op in _BINARY:
            return self._strict(args, lambda a, b: f"({a} {_BINARY[op]} {b})")
        if op in _UNARY:
            return self._strict(args, lambda a: _UNARY[op].format(a))
        if op == "div":
            d = self._temp()
            return self._strict(args, lambda a, b: f"({a} / {d} if ({d} := {b}) else None)")
        if op == "tofloat":
            return self._strict(args, lambda a: f"({a} / {10**e.value})")
        if op == "scale":
            return self._strict(args, lambda a: f"({a} * {e.value})")
        if op in ("and", "or"):
            parts = [self.gen(a) for a in args]
            if not e.nullable:
                return "(" + f" {op} ".join(parts) + ")"
            return f"_{op}3({', '.join(parts)})"
        if op == "isnull":
            return f"({self.gen(args[0])} is None)"
        if op == "case":
            pairs = zip(args[:-1:2], args[1::2], strict=True)
            body = " ".join(f"{self.gen(v)} if {self.gen(c)} else" for c, v in pairs)
            return f"({body} {self.gen(args[-1])})"
        if op == "coalesce":
            return f"_coalesce({', '.join(map(self.gen, args))})"
        if op == "in":
            members, has_null = e.value
            name = self.const(members)
            if has_null:
                return self._strict(args, lambda a: f"_in3({a}, {name}, True)")
            return self._strict(args, lambda a: f"({a} in {name})")
        if op == "like":
            return self._strict(args, lambda a: self._like(a, e.value))
        if op == "substr":
            return self._strict(args, self._substr)
        if op == "concat":
            return self._strict(args, lambda *a: "(" + " + ".join(a) + ")")
        raise Unsupported(f"expression {op}")

    def _like(self, a: str, pattern: str) -> str:
        core = pattern.strip("%")
        if core and "%" not in core and "_" not in core:
            name = self.const(core)
            if pattern == f"%{core}%":
                return f"({name} in {a})"
            if pattern == f"{core}%":
                return f"{a}.startswith({name})"
            if pattern == f"%{core}":
                return f"{a}.endswith({name})"
        return f"({self.const(like_regex(pattern))}({a}) is not None)"

    @staticmethod
    def _substr(s: str, start: str, length: str | None = None) -> str:
        end = "" if length is None else f"{start} - 1 + {length}"
        return f"{s}[{start} - 1:{end}]"

    # -- fragments shared by the operator kernels --

    def tuple(self, exprs) -> str:
        return "(" + "".join(self.gen(e) + ", " for e in exprs) + ")"

    def key(self, exprs) -> str:
        """A join or group key: the bare value for one column, else a tuple."""
        return self.gen(exprs[0]) if len(exprs) == 1 else self.tuple(exprs)

    def condition(self, preds) -> str:
        """A test that is truthy only when every predicate is TRUE (not NULL)."""
        return " and ".join(self.gen(p) for p in preds) or "True"

    def compile(self, source: str, name: str) -> Callable:
        env = self.env
        exec(compile(source, f"<ivm:{name}>", "exec"), env)  # noqa: S102
        return env[name]
