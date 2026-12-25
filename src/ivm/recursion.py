"""Incremental fixed points: WITH RECURSIVE that survives deletions.

The difficulty. Take ``reach`` over the edges A->B, B->C, C->B. Delete A->B and
B, C must disappear from reach(A). A maintainer that only counts derivations
fails: B is still "derived" from C and C from B, so their counts stay positive
and the unsupported cycle keeps itself alive.

The fix (from differential dataflow and DBSP) is to remember *when* each row
was derived. Every change inside the loop carries the iteration at which it
happens. Row x being present from iteration 3 onwards is stored as {3: +1}. A
derivation of B at iteration 2 through C at iteration 1 cannot support C at
iteration 1, so cyclic support is impossible: iterations only point backwards.

A new transaction then edits this history. Changes are processed in iteration
order, and each operator emits its result at the iteration where it takes
effect, which is the later of the iterations of the rows it combined:

* join: a row that appears at iteration i, matched with one that appears at j,
  produces output at max(i, j), possibly in a *future* iteration of this run.
* distinct: when a row's history changes, compare the set-valued history before
  and after and emit the difference at every iteration where they differ.

Work is proportional to how much of the derivation history changes, not to the
size of the fixed point.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from . import plan as p
from .errors import IterationLimit, Unsupported
from .expr import CodeGen
from .operators import MapOp, Operator, _pair_columns, _skip_null_keys
from .zset import ZSet, add_into, negate

TimedOut = dict  # iteration -> ZSet
MAX_ITERATIONS = 10_000


# --- timed operators -------------------------------------------------------


class TimedMap:
    def __init__(self, node: p.Map):
        self.op = MapOp(node)

    def process(self, port: int, d: ZSet, t: int) -> TimedOut:
        return {t: self.op.step([d])}


class TimedCombine:
    def __init__(self, signs: tuple[int, ...]):
        self.signs = signs

    def process(self, port, d, t):
        return {t: d if self.signs[port] > 0 else negate(d)}


def timed_probe_kernel(node: p.Join, side: str):
    """Join a delta at iteration t against an index of ``key -> {(row, j): weight}``."""
    g = CodeGen()
    mine, other = ("l", "r") if side == "left" else ("r", "l")
    g.column = lambda i: f"{mine}[{i}]"
    key = g.key(node.lkeys if side == "left" else node.rkeys)
    g.column = _pair_columns(node)
    src = f"""
def kernel(d, t, idx, outs):
 for {mine}, w in d.items():
  m = idx.get({key})
  if m:
   for ({other}, j), v in m.items():
    if {g.condition(node.preds)}:
     k = {g.tuple(node.exprs)}
     out = outs[t if t > j else j]
     n = out.get(k, 0) + w * v
     if n: out[k] = n
     else: del out[k]
"""
    return g.compile(src, "kernel")


def timed_index_kernel(keys, null_safe: bool):
    g = CodeGen()
    key = g.key(keys)
    src = f"""
def kernel(d, t, idx):
 for r, w in d.items():
  k = {key}
{_skip_null_keys(keys, key, null_safe)}  m = idx.setdefault(k, {{}})
  e = (r, t)
  n = m.get(e, 0) + w
  if n: m[e] = n
  else:
   del m[e]
   if not m: del idx[k]
"""
    return g.compile(src, "kernel")


class TimedJoin:
    def __init__(self, node: p.Join):
        self.index: tuple[dict, dict] = ({}, {})
        self.put = [
            timed_index_kernel(node.lkeys, node.null_safe),
            timed_index_kernel(node.rkeys, node.null_safe),
        ]
        self.probe = [timed_probe_kernel(node, "left"), timed_probe_kernel(node, "right")]

    def process(self, port, d, t):
        outs: TimedOut = defaultdict(dict)
        # Each pair of entries meets exactly once: when the later-processed one
        # arrives, the earlier one is already in its index.
        self.probe[port](d, t, self.index[1 - port], outs)
        self.put[port](d, t, self.index[port])
        return outs

    def state_rows(self):
        return sum(len(m) for idx in self.index for m in idx.values())


class TimedDistinct:
    def __init__(self) -> None:
        self.history: dict[tuple, dict[int, int]] = {}  # row -> {iteration: weight}

    @staticmethod
    def presence(history: dict[int, int]) -> dict[int, int]:
        """Iterations at which the row becomes present (+1) or absent (-1)."""
        out, total, present = {}, 0, False
        for t in sorted(history):
            total += history[t]
            if (total > 0) != present:
                present = not present
                out[t] = 1 if present else -1
        return out

    def process(self, port, d, t):
        outs: TimedOut = defaultdict(dict)
        for row, w in d.items():
            h = self.history.setdefault(row, {})
            old = self.presence(h)
            n = h.get(t, 0) + w
            if n:
                h[t] = n
            else:
                del h[t]
                if not h:
                    del self.history[row]
            new = self.presence(h)
            if old != new:
                for i in old.keys() | new.keys():
                    change = new.get(i, 0) - old.get(i, 0)
                    if change:
                        outs[i][row] = change
        return outs

    def state_rows(self):
        return sum(len(h) for h in self.history.values())


# --- the loop --------------------------------------------------------------


def external_inputs(node: p.Recurse) -> list[p.Node]:
    """Maximal sub-plans of the step that do not mention the recursive relation.

    They run in the ordinary circuit and enter the loop at iteration 0.
    """
    found: list[p.Node] = []

    def walk(n: p.Node) -> None:
        if not p.references(n, node.name):
            if n not in found:
                found.append(n)
            return
        for c in n.children:
            walk(c)

    walk(node.step)
    return found


def check_monotone(node: p.Recurse) -> None:
    """Reject recursion through negation or aggregation, which has no unique fixed point."""

    def walk(n: p.Node) -> None:
        if not p.references(n, node.name) or isinstance(n, p.RecRef):
            return
        if isinstance(n, p.Combine):
            for c, sign in zip(n.inputs, n.signs, strict=True):
                if sign < 0 and p.references(c, node.name):
                    raise Unsupported("recursion through EXCEPT, NOT EXISTS or an outer join")
        elif not isinstance(n, p.Map | p.Join | p.Distinct):
            raise Unsupported(f"recursion through {type(n).__name__}")
        for c in n.children:
            walk(c)

    walk(node.step)


class RecurseOp(Operator):
    """Runs a loop body to a fixed point; input 0 is the base, the rest are external."""

    def __init__(self, node: p.Recurse, externals: list[p.Node]):
        check_monotone(node)
        self.name = node.name
        self.ops: list = []
        self.consumers: list[list[tuple[int, int]]] = []  # op -> [(op, port)]
        self.feedback: list[tuple[int, int]] = []  # ports reading the recursive relation
        self.inputs: list[list[tuple[int, int]]] = [[] for _ in range(1 + len(externals))]
        self.externals = externals
        self.iterations = 0

        body = self._build(node.step)
        head = self._add(TimedCombine((1, 1)))
        self.inputs[0].append((head, 0))
        self._connect(body, (head, 1))
        if node.dedup:
            out = self._add(TimedDistinct())
            self.consumers[head].append((out, 0))
            head = out
        self.head = head

    def _add(self, op) -> int:
        self.ops.append(op)
        self.consumers.append([])
        return len(self.ops) - 1

    def _connect(self, source, target: tuple[int, int]) -> None:
        kind, i = source
        if kind == "op":
            self.consumers[i].append(target)
        elif kind == "input":
            self.inputs[i].append(target)
        else:
            self.feedback.append(target)

    def _build(self, n: p.Node):
        """Create timed operators bottom-up, so ops are in topological order."""
        if isinstance(n, p.RecRef) and n.name == self.name:
            return "feedback", 0
        if not p.references(n, self.name):
            return "input", 1 + self.externals.index(n)
        sources = [self._build(c) for c in n.children]
        match n:
            case p.Map():
                op = TimedMap(n)
            case p.Join():
                op = TimedJoin(n)
            case p.Combine():
                op = TimedCombine(n.signs)
            case _:
                op = TimedDistinct()
        i = self._add(op)
        for port, s in enumerate(sources):
            self._connect(s, (i, port))
        return "op", i

    def step(self, deltas):
        # pending[t][(op, port)] is the change waiting to be processed at iteration t.
        pending: dict[int, dict[tuple[int, int], ZSet]] = {}

        def send(targets, t: int, d: ZSet) -> None:
            if not d:
                return
            slot = pending.setdefault(t, {})
            for target in targets:
                if target in slot:
                    add_into(slot[target], d)
                else:
                    slot[target] = dict(d)

        for ports, d in zip(self.inputs, deltas, strict=True):
            send(ports, 0, d)
        result: ZSet = {}
        self.iterations = 0
        while pending:
            t = min(pending)
            if t > MAX_ITERATIONS:
                raise IterationLimit(
                    f"recursive view {self.name} passed {MAX_ITERATIONS} iterations; "
                    "it probably generates new values forever"
                )
            self.iterations += 1
            self._run_iteration(t, pending, send, result)
        return result

    def _run_iteration(self, t: int, pending, send: Callable, result: ZSet) -> None:
        slot = pending[t]
        for i, op in enumerate(self.ops):
            for port in (0, 1):
                d = slot.pop((i, port), None)
                if not d:
                    continue
                for t2, out in op.process(port, d, t).items():
                    send(self.consumers[i], t2, out)
                    if i == self.head and out:
                        add_into(result, out)
                        send(self.feedback, t2 + 1, out)
        del pending[t]

    def state_rows(self):
        return sum(op.state_rows() for op in self.ops if hasattr(op, "state_rows"))
