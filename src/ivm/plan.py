"""Relational plan nodes and the rewrites applied to them.

Nodes are immutable and compare by structure, which is what lets the circuit
share one operator between two views that contain the same sub-query.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

from .expr import Expr, col, columns, remap, substitute
from .types import FLOAT, INT, Type

Column = tuple[Type, bool]  # (type, nullable)


@dataclass(frozen=True)
class Node:
    @cached_property
    def columns(self) -> tuple[Column, ...]:
        raise NotImplementedError

    @property
    def children(self) -> tuple[Node, ...]:
        return ()

    @cached_property
    def _hash(self) -> int:
        own = tuple(getattr(self, f) for f in self.__dataclass_fields__)
        return hash((type(self).__name__, own))

    def col(self, i: int) -> Expr:
        return col(i, *self.columns[i])

    def cols(self) -> tuple[Expr, ...]:
        return tuple(self.col(i) for i in range(len(self.columns)))


def _node(cls):
    """Frozen dataclass with a cached structural hash."""
    cls = dataclass(frozen=True, eq=True)(cls)
    cls.__hash__ = lambda self: self._hash
    return cls


@_node
class Scan(Node):
    """Read the listed columns of a base table."""

    table: str
    picks: tuple[int, ...]
    schema: tuple[Column, ...]

    @cached_property
    def columns(self):
        return tuple(self.schema[i] for i in self.picks)


@_node
class Unit(Node):
    """One row with no columns: the source for SELECT without FROM."""

    @cached_property
    def columns(self):
        return ()


@_node
class Map(Node):
    """Filter by ``preds`` and compute ``exprs`` (a linear operator)."""

    input: Node
    preds: tuple[Expr, ...]
    exprs: tuple[Expr, ...]

    @cached_property
    def columns(self):
        return tuple((e.type, e.nullable) for e in self.exprs)

    @property
    def children(self):
        return (self.input,)


@_node
class Join(Node):
    """Inner equi-join with a residual filter and projection over left + right columns.

    With ``null_safe`` keys match when both are NULL (IS NOT DISTINCT FROM),
    as set operations need; otherwise a NULL key matches nothing.
    """

    left: Node
    right: Node
    lkeys: tuple[Expr, ...]
    rkeys: tuple[Expr, ...]
    preds: tuple[Expr, ...]
    exprs: tuple[Expr, ...]
    null_safe: bool = False

    @cached_property
    def columns(self):
        return tuple((e.type, e.nullable) for e in self.exprs)

    @property
    def children(self):
        return (self.left, self.right)


@_node
class Combine(Node):
    """Weighted sum of inputs: UNION ALL uses signs +, +; an anti-join uses +, -."""

    inputs: tuple[Node, ...]
    signs: tuple[int, ...]

    @cached_property
    def columns(self):
        cols = zip(*(n.columns for n in self.inputs), strict=True)
        return tuple((c[0][0], any(n for _, n in c)) for c in cols)

    @property
    def children(self):
        return self.inputs


@_node
class Distinct(Node):
    input: Node

    @cached_property
    def columns(self):
        return self.input.columns

    @property
    def children(self):
        return (self.input,)


@dataclass(frozen=True)
class Agg:
    fn: str  # count, sum, avg, min, max
    arg: Expr | None = None  # None means COUNT(*)
    distinct: bool = False

    @property
    def column(self) -> Column:
        if self.fn == "count":
            return INT, False
        if self.fn == "avg":
            return FLOAT, True
        return self.arg.type, True


@_node
class Aggregate(Node):
    """Group by ``keys``; with no keys there is always exactly one output row."""

    input: Node
    keys: tuple[Expr, ...]
    aggs: tuple[Agg, ...]

    @cached_property
    def columns(self):
        out = [(k.type, k.nullable) for k in self.keys]
        for a in self.aggs:
            t, nullable = a.column
            # In a non-empty group, an aggregate over a non-null argument is not null.
            if nullable and self.keys and not a.arg.nullable:
                nullable = False
            out.append((t, nullable))
        return tuple(out)

    @property
    def children(self):
        return (self.input,)


@_node
class TopK(Node):
    """ORDER BY ... LIMIT; ``order`` holds (column, descending, nulls_first)."""

    input: Node
    order: tuple[tuple[int, bool, bool], ...]
    limit: int
    offset: int

    @cached_property
    def columns(self):
        return self.input.columns

    @property
    def children(self):
        return (self.input,)


@_node
class RecRef(Node):
    """The recursive relation as seen from inside its own definition."""

    name: str
    schema: tuple[Column, ...]

    @cached_property
    def columns(self):
        return self.schema


@_node
class Recurse(Node):
    """Least fixed point of X = base + step(X), with duplicates removed if ``dedup``."""

    name: str
    base: Node
    step: Node
    dedup: bool
    schema: tuple[Column, ...]

    @cached_property
    def columns(self):
        return self.schema

    @property
    def children(self):
        return (self.base, self.step)


# --- helpers ---------------------------------------------------------------


def with_children(node: Node, kids: list[Node]) -> Node:
    match node:
        case Join():
            return replace(node, left=kids[0], right=kids[1])
        case Combine():
            return replace(node, inputs=tuple(kids))
        case Recurse():
            return replace(node, base=kids[0], step=kids[1])
        case _ if kids:
            return replace(node, input=kids[0])
    return node


def references(node: Node, name: str) -> bool:
    if isinstance(node, RecRef):
        return node.name == name
    return any(references(c, name) for c in node.children)


def identity(node: Node) -> bool:
    """True if a Map or Join projection returns its input columns unchanged."""
    width = sum(len(c.columns) for c in node.children)
    return [e.value if e.op == "col" else None for e in node.exprs] == list(range(width))


def fuse(node: Node) -> Node:
    """Merge a Map into the Map or Join below it, so one loop does both."""
    node = with_children(node, [fuse(c) for c in node.children])
    if isinstance(node, Map):
        below = node.input
        if isinstance(below, Map | Join):
            preds = tuple(substitute(p, below.exprs) for p in node.preds)
            exprs = tuple(substitute(e, below.exprs) for e in node.exprs)
            return replace(below, preds=below.preds + preds, exprs=exprs)
        if not node.preds and identity(node):
            return below
    return node


def _needs(exprs) -> set[int]:
    out: set[int] = set()
    for e in exprs:
        out |= columns(e)
    return out


def _positions(needed: set[int]) -> dict[int, int]:
    return {old: new for new, old in enumerate(sorted(needed))}


def prune(node: Node, needed: set[int] | None = None) -> Node:
    """Return a node that outputs exactly the ``needed`` columns, in order.

    Stateful operators keep whole rows, so dropping unused columns early is
    the main memory optimisation in the engine.
    """
    width = len(node.columns)
    if needed is None:
        needed = set(range(width))
    keep = sorted(needed)
    match node:
        case Scan():
            return replace(node, picks=tuple(node.picks[i] for i in keep))
        case Map():
            exprs = [node.exprs[i] for i in keep]
            below = _needs([*exprs, *node.preds])
            m = _positions(below)
            return Map(
                prune(node.input, below),
                tuple(remap(p, m) for p in node.preds),
                tuple(remap(e, m) for e in exprs),
            )
        case Join():
            exprs = [node.exprs[i] for i in keep]
            nl = len(node.left.columns)
            used = _needs([*exprs, *node.preds])
            lneed = {i for i in used if i < nl} | _needs(node.lkeys)
            rneed = {i - nl for i in used if i >= nl} | _needs(node.rkeys)
            lm, rm = _positions(lneed), _positions(rneed)
            both = lm | {i + nl: p + len(lneed) for i, p in rm.items()}
            return Join(
                prune(node.left, lneed),
                prune(node.right, rneed),
                tuple(remap(k, lm) for k in node.lkeys),
                tuple(remap(k, rm) for k in node.rkeys),
                tuple(remap(p, both) for p in node.preds),
                tuple(remap(e, both) for e in exprs),
                node.null_safe,
            )
        case Combine():
            return replace(node, inputs=tuple(prune(c, needed) for c in node.inputs))
        case Aggregate():
            nk = len(node.keys)
            aggs = [node.aggs[i - nk] for i in keep if i >= nk]
            below = _needs([*node.keys, *(a.arg for a in aggs if a.arg is not None)])
            m = _positions(below)
            out = Aggregate(
                prune(node.input, below),
                tuple(remap(k, m) for k in node.keys),
                tuple(Agg(a.fn, a.arg and remap(a.arg, m), a.distinct) for a in aggs),
            )
            picks = [i for i in keep if i < nk] + [nk + j for j in range(len(aggs))]
        case Recurse() | Distinct() | TopK():
            out = with_children(node, [prune(c) for c in node.children])
            picks = keep
        case _:
            out, picks = node, keep
    if picks == list(range(len(out.columns))):
        return out
    return Map(out, (), tuple(out.col(i) for i in picks))


def optimize(node: Node) -> Node:
    return fuse(prune(fuse(node)))


def describe(node: Node, depth: int = 0) -> str:
    """Indented text form used by EXPLAIN."""
    pad = "  " * depth

    def show(exprs):
        return ", ".join(map(str, exprs))

    match node:
        case Scan():
            text = f"Scan {node.table} columns={list(node.picks)}"
        case Map():
            text = f"Map [{show(node.exprs)}]"
            text += f" where {show(node.preds)}" if node.preds else ""
        case Join():
            on = ", ".join(f"{a}={b}" for a, b in zip(node.lkeys, node.rkeys, strict=True))
            text = f"Join on ({on}) -> [{show(node.exprs)}]"
            text += f" where {show(node.preds)}" if node.preds else ""
        case Aggregate():
            aggs = ", ".join(
                f"{a.fn}({'distinct ' if a.distinct else ''}{'*' if a.arg is None else a.arg})"
                for a in node.aggs
            )
            text = f"Aggregate by ({show(node.keys)}) [{aggs}]"
        case Combine():
            text = "Combine " + " ".join("+" if s > 0 else "-" for s in node.signs)
        case TopK():
            text = f"TopK order={list(node.order)} limit={node.limit} offset={node.offset}"
        case Recurse():
            text = f"Recurse {node.name} ({'set' if node.dedup else 'bag'})"
        case RecRef():
            text = f"RecRef {node.name}"
        case _:
            text = type(node).__name__
    return "\n".join([pad + text, *(describe(c, depth + 1) for c in node.children)])
