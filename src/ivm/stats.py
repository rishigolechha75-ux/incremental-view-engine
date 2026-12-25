"""Cardinality estimates and join ordering.

Estimates come from the rows present when the view is created: exact row
counts, exact distinct counts, and filter selectivity measured on a sample.
A bad estimate can only make a view slower, never wrong.
"""

from __future__ import annotations

from itertools import islice

from . import expr as x
from . import plan as p
from .expr import CodeGen, Expr
from .zset import ZSet

SAMPLE = 2000
DEFAULT_ROWS = 1000.0
RESIDUAL_SELECTIVITY = 0.3


class Estimator:
    def __init__(self, tables: dict[str, ZSet]):
        self.tables = tables
        self._distinct: dict[tuple[str, int], int] = {}
        self._rows: dict[p.Node, float] = {}

    def rows(self, node: p.Node) -> float:
        if node not in self._rows:
            self._rows[node] = max(self._estimate(node), 1.0)
        return self._rows[node]

    def _estimate(self, node: p.Node) -> float:
        match node:
            case p.Scan():
                return float(len(self.tables.get(node.table, ())))
            case p.Unit():
                return 1.0
            case p.Map():
                return self.rows(node.input) * self._selectivity(node)
            case p.Aggregate():
                groups = 1.0
                for k in node.keys:
                    groups *= self.distinct(node.input, k)
                return min(groups, self.rows(node.input))
            case p.Join():
                size = self.rows(node.left) * self.rows(node.right)
                for a, b in zip(node.lkeys, node.rkeys, strict=True):
                    size /= max(self.distinct(node.left, a), self.distinct(node.right, b))
                return size * RESIDUAL_SELECTIVITY ** len(node.preds)
            case p.Combine():
                return max(self.rows(c) for c in node.inputs)
            case p.TopK():
                return min(float(node.limit), self.rows(node.input))
            case p.Distinct():
                return self.rows(node.input)
        return DEFAULT_ROWS

    def _selectivity(self, node: p.Map) -> float:
        if not node.preds:
            return 1.0
        if not isinstance(node.input, p.Scan) or not self.tables.get(node.input.table):
            return RESIDUAL_SELECTIVITY ** len(node.preds)
        table = self.tables[node.input.table]
        stride = max(1, len(table) // SAMPLE)
        sample = list(islice(table, 0, None, stride))
        g = CodeGen()
        g.column = lambda i: f"r[{node.input.picks[i]}]"
        src = f"def kernel(rows):\n return sum(1 for r in rows if {g.condition(node.preds)})"
        return max(g.compile(src, "kernel")(sample), 0.5) / len(sample)

    def distinct(self, node: p.Node, e: Expr) -> float:
        """Estimated number of distinct values of ``e`` over ``node``."""
        while isinstance(node, p.Map) and e.op == "col":
            limit = self.rows(node)
            e, node = node.exprs[e.value], node.input
            return min(limit, self.distinct(node, e))
        if e.op == "col" and isinstance(node, p.Scan):
            key = (node.table, node.picks[e.value])
            if key not in self._distinct:
                rows = self.tables.get(node.table, ())
                self._distinct[key] = len({r[key[1]] for r in rows})
            return max(1.0, float(self._distinct[key]))
        return self.rows(node)

    def join_order(self, rels: list[tuple[p.Node, int, int]], conds: list[Expr]) -> list[int]:
        """Left-deep join order minimising the total size of intermediate results.

        Dynamic programming over subsets: best[S] is the cheapest way to join
        the relations in S. ``rels`` holds (plan, first column, end column).
        """
        n = len(rels)
        if n <= 1 or n > 12:
            return list(range(n))

        def owner(c: int) -> int:
            return next(i for i, (_, s, e) in enumerate(rels) if s <= c < e)

        edges = []  # (set of relations as a bit mask, selectivity)
        for c in conds:
            mask = 0
            for column in x.columns(c):
                mask |= 1 << owner(column)
            sel = RESIDUAL_SELECTIVITY
            if c.op == "eq" and all(a.op == "col" for a in c.args):
                counts = []
                for a in c.args:
                    plan, start, _ = rels[owner(a.value)]
                    counts.append(self.distinct(plan, plan.col(a.value - start)))
                sel = 1 / max(counts)
            edges.append((mask, sel))
        sizes = [self.rows(plan) for plan, _, _ in rels]
        best = {1 << i: (0.0, sizes[i], [i]) for i in range(n)}
        for _ in range(n - 1):
            grown: dict[int, tuple[float, float, list[int]]] = {}
            for mask, (cost, size, order) in best.items():
                for i in range(n):
                    bit = 1 << i
                    if mask & bit:
                        continue
                    new = mask | bit
                    out = size * sizes[i]
                    for em, sel in edges:
                        if em & bit and em & new == em:
                            out *= sel
                    cand = (cost + out, out, [*order, i])
                    if new not in grown or cand[0] < grown[new][0]:
                        grown[new] = cand
            best = grown
        return next(iter(best.values()))[2]
