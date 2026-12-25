"""The dataflow graph: operators wired together and run once per transaction."""

from __future__ import annotations

from dataclasses import dataclass

from . import plan as p
from .operators import (
    AggregateOp,
    CombineOp,
    DistinctOp,
    JoinOp,
    MapOp,
    Operator,
    ScanOp,
    TopKOp,
    UnitOp,
)  # fmt: skip
from .recursion import RecurseOp, external_inputs
from .zset import ZSet, add_into

_OPS = {
    p.Map: MapOp, p.Scan: ScanOp, p.Unit: lambda n: UnitOp(), p.Combine: CombineOp,
    p.Join: JoinOp, p.Distinct: DistinctOp, p.Aggregate: AggregateOp, p.TopK: TopKOp,
}  # fmt: skip


@dataclass
class Vertex:
    node: p.Node
    op: Operator
    inputs: tuple[p.Node, ...]
    refs: int = 0


class Circuit:
    """Operators keyed by plan node, so equal sub-plans of different views share state."""

    def __init__(self) -> None:
        self.vertices: dict[p.Node, Vertex] = {}  # insertion order is topological

    def _make(self, node: p.Node) -> Vertex:
        if isinstance(node, p.Recurse):
            externals = external_inputs(node)
            return Vertex(node, RecurseOp(node, externals), (node.base, *externals))
        return Vertex(node, _OPS[type(node)](node), node.children)

    def _build(self, node: p.Node) -> None:
        if node in self.vertices:
            return
        vertex = self._make(node)
        for child in vertex.inputs:
            self._build(child)
        self.vertices[node] = vertex

    def add(self, root: p.Node, tables: dict[str, ZSet]) -> ZSet:
        """Add a view and return its contents for the current table contents.

        New operators have to be brought up to date. The whole view is built
        and loaded in a private circuit; operators that already exist here are
        then kept, and only the missing ones are moved across.
        """
        private = Circuit()
        private._build(root)
        outputs = private.step(tables, first=True)
        for node, vertex in private.vertices.items():
            mine = self.vertices.setdefault(node, vertex)
            for child in mine.inputs if mine is vertex else ():
                self.vertices[child].refs += 1
        self.vertices[root].refs += 1
        return outputs.get(root, {})

    def remove(self, root: p.Node) -> None:
        """Drop one use of ``root`` and every operator nothing else needs."""
        vertex = self.vertices[root]
        vertex.refs -= 1
        if vertex.refs == 0:
            del self.vertices[root]
            for child in vertex.inputs:
                self.remove(child)

    def step(self, changes: dict[str, ZSet], first: bool = False) -> dict[p.Node, ZSet]:
        """Push table changes through the graph; returns every non-empty output delta."""
        deltas: dict[p.Node, ZSet] = {}
        empty: ZSet = {}
        for node, vertex in self.vertices.items():
            if isinstance(node, p.Scan):
                inputs = [changes.get(node.table, empty)]
            else:
                inputs = [deltas.get(c, empty) for c in vertex.inputs]
            out = add_into({}, vertex.op.initial()) if first else empty
            if any(inputs):
                delta = vertex.op.step(inputs)
                out = add_into(out, delta) if first else delta
            if out:
                deltas[node] = out
        return deltas

    def state_rows(self) -> int:
        return sum(v.op.state_rows() for v in self.vertices.values())
