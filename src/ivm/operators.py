"""Delta operators: each consumes changes to its inputs and emits its output change.

Every operator obeys one contract. If its inputs so far sum to I and a change
dI arrives, it returns exactly Q(I + dI) - Q(I), where Q is the ordinary batch
meaning of the operator. Correctness of a whole circuit follows by composition.

* Map and Combine are linear: Q(I + dI) - Q(I) = Q(dI), so they keep no state.
* Join is bilinear: d(L x R) = dL x R + (L + dL) x dR. It keeps both inputs,
  each hashed on the join key.
* Distinct, Aggregate and TopK are not linear. They keep per-row, per-group or
  ordered state, and emit "retract the old answer, insert the new one".

Inner loops are generated as Python source with the row expressions inlined.
"""

from __future__ import annotations

from bisect import bisect_left, insort

from . import plan as p
from .expr import CodeGen, Expr
from .types import FLOAT, Type
from .zset import ZSet, add_into, difference

# Appends weight ``n`` for row ``k`` to the Z-set ``out``; shared by all kernels.
_EMIT = """
{i}n = get(k, 0) + {w}
{i}if n: out[k] = n
{i}else: del out[k]
"""


def _emit(indent: int, w: str) -> str:
    return _EMIT.format(i=" " * indent, w=w)


class Operator:
    """Base class. ``step`` takes one delta per input and returns the output delta."""

    def step(self, deltas: list[ZSet]) -> ZSet:
        raise NotImplementedError

    def initial(self) -> ZSet:
        """Output for empty inputs (only global aggregates have a non-empty one)."""
        return {}

    def state_rows(self) -> int:
        """Number of rows held in memory, for reporting."""
        return 0


# --- linear ----------------------------------------------------------------


def map_kernel(preds, exprs, identity: bool):
    g = CodeGen()
    cond, out = g.condition(preds), "r" if identity else g.tuple(exprs)
    test = f"if {cond}:" if preds else "if True:"
    if identity:
        src = f"def kernel(d):\n return {{r: w for r, w in d.items() if {cond}}}"
    else:
        src = (
            f"def kernel(d):\n out = {{}}\n get = out.get\n for r, w in d.items():\n"
            f"  {test}\n   k = {out}{_emit(3, 'w')} return out"
        )
    return g.compile(src, "kernel")


class MapOp(Operator):
    def __init__(self, node: p.Map):
        self.kernel = map_kernel(node.preds, node.exprs, p.identity(node))

    def step(self, deltas):
        return self.kernel(deltas[0])


class ScanOp(Operator):
    """Projects changes of a base table onto the columns the plan uses."""

    def __init__(self, node: p.Scan):
        self.whole = node.picks == tuple(range(len(node.schema)))
        exprs = [Expr("col", (), i, *node.schema[i]) for i in node.picks]
        self.kernel = map_kernel((), exprs, self.whole)

    def step(self, deltas):
        return deltas[0] if self.whole else self.kernel(deltas[0])


class UnitOp(Operator):
    def initial(self):
        return {(): 1}

    def step(self, deltas):
        return {}


class CombineOp(Operator):
    def __init__(self, node: p.Combine):
        self.signs = node.signs

    def step(self, deltas):
        out: ZSet = {}
        for d, sign in zip(deltas, self.signs, strict=True):
            add_into(out, d if sign > 0 else {r: -w for r, w in d.items()})
        return out


# --- join ------------------------------------------------------------------


def _skip_null_keys(keys, key_src: str, null_safe: bool) -> str:
    """Rows with a NULL join key can never match, so they are not indexed."""
    if null_safe or not any(k.nullable for k in keys):
        return ""
    if len(keys) == 1:
        return "  if k is None: continue\n"
    return "  if None in k: continue\n"


def index_kernel(keys, null_safe: bool):
    """Code that applies a delta to a hash index ``key -> {row: weight}``."""
    g = CodeGen()
    key = g.key(keys)
    src = (
        f"def kernel(d, idx):\n for r, w in d.items():\n  k = {key}\n"
        f"{_skip_null_keys(keys, key, null_safe)}"
        "  m = idx.get(k)\n"
        "  if m is None: idx[k] = {r: w}\n"
        "  else:\n"
        "   n = m.get(r, 0) + w\n"
        "   if n: m[r] = n\n"
        "   else:\n"
        "    del m[r]\n"
        "    if not m: del idx[k]"
    )
    return g.compile(src, "kernel")


def _pair_columns(node: p.Join):
    nl = len(node.left.columns)
    return lambda i: f"l[{i}]" if i < nl else f"r[{i - nl}]"


def probe_kernel(node: p.Join, side: str):
    """Code that joins a delta on ``side`` against the other side's index."""
    g = CodeGen()
    mine, other = ("l", "r") if side == "left" else ("r", "l")
    g.column = lambda i: f"{mine}[{i}]"
    key = g.key(node.lkeys if side == "left" else node.rkeys)
    g.column = _pair_columns(node)
    out = "l + r" if p.identity(node) else g.tuple(node.exprs)
    src = (
        f"def kernel(d, idx, out):\n get = out.get\n for {mine}, w in d.items():\n"
        f"  m = idx.get({key})\n  if m:\n   for {other}, v in m.items():\n"
        f"    if {g.condition(node.preds)}:\n     k = {out}{_emit(5, 'w * v')} return out"
    )
    return g.compile(src, "kernel")


class JoinOp(Operator):
    def __init__(self, node: p.Join):
        self.left: dict = {}
        self.right: dict = {}
        self.put_left = index_kernel(node.lkeys, node.null_safe)
        self.put_right = index_kernel(node.rkeys, node.null_safe)
        self.probe_left = probe_kernel(node, "left")
        self.probe_right = probe_kernel(node, "right")

    def step(self, deltas):
        dl, dr = deltas
        out: ZSet = {}
        if dl:
            self.probe_left(dl, self.right, out)  # dL x R (R before this step)
            self.put_left(dl, self.left)
        if dr:
            self.probe_right(dr, self.left, out)  # (L + dL) x dR
            self.put_right(dr, self.right)
        return out

    def state_rows(self):
        return sum(len(m) for idx in (self.left, self.right) for m in idx.values())


# --- distinct --------------------------------------------------------------


class DistinctOp(Operator):
    def __init__(self, node: p.Distinct):
        self.count: ZSet = {}

    def step(self, deltas):
        out, count = {}, self.count
        for r, w in deltas[0].items():
            old = count.get(r, 0)
            new = old + w
            if new:
                count[r] = new
            else:
                del count[r]
            if old <= 0 < new:
                out[r] = 1
            elif new <= 0 < old:
                out[r] = -1
        return out

    def state_rows(self):
        return len(self.count)


# --- aggregation -----------------------------------------------------------


class SortedBag:
    """A multiset that can report its smallest and largest element after deletions.

    MIN and MAX are the aggregates that a running total cannot maintain: when
    the current minimum is deleted, the next one must be known. New values are
    buffered and merged on demand, so bulk loading costs one sort.
    """

    __slots__ = ("count", "items", "fresh")

    def __init__(self) -> None:
        self.count: dict = {}
        self.items: list = []
        self.fresh: list = []

    def add(self, v, w: int) -> None:
        old = self.count.get(v, 0)
        new = old + w
        if new:
            self.count[v] = new
            if not old:
                self.fresh.append(v)
        else:
            del self.count[v]
            self._merge()
            del self.items[bisect_left(self.items, v)]

    def _merge(self) -> None:
        if len(self.fresh) > 8:
            self.items += self.fresh
            self.items.sort()
        else:
            for v in self.fresh:
                insort(self.items, v)
        self.fresh = []

    def min(self):
        self._merge()
        return self.items[0] if self.items else None

    def max(self):
        self._merge()
        return self.items[-1] if self.items else None


# A float is an integer times a power of two, never smaller than 2**-1074, so
# scaling by 2**1074 makes every float an exact integer. Sums kept this way
# return to exactly the old value when a row is deleted.
_FLOAT_SHIFT = 1 << 1074


def exact_float(v: float) -> int:
    n, d = v.as_integer_ratio()
    return n * (_FLOAT_SHIFT // d)


class AggregateOp(Operator):
    """Keeps an accumulator list per group: ``[row count, slot, slot, ...]``."""

    def __init__(self, node: p.Aggregate):
        self.is_global = not node.keys
        self.groups: dict = {}
        self._compile(node)
        if self.is_global:
            self.groups[()] = self.new_state(0)

    def _compile(self, node: p.Aggregate) -> None:
        g = CodeGen()
        g.env.update(SortedBag=SortedBag, exact_float=exact_float, add_item=_add_item)
        init: list[str] = ["w"]  # slot 0: number of rows in the group
        updates: list[str] = []
        outputs: list[str] = []

        def slot(initial: str) -> str:
            init.append(initial)
            return f"s[{len(init) - 1}]"

        for n, a in enumerate(node.aggs):
            if a.arg is None:
                outputs.append("s[0]")
                continue
            v, body = f"v{n}", []
            exact = a.arg.type.kind == "float"
            count = "s[0]"
            if a.distinct:
                bag = slot("{}")
                body.append(f"add_item({bag}, {v}, w)")
                if a.fn == "count":
                    outputs.append(f"len({bag})")
                else:
                    total = f"sum({f'map(exact_float, {bag})' if exact else bag})"
                    outputs.append(self._ratio(a.fn, total, f"len({bag})", a.arg.type))
            elif a.fn in ("min", "max"):
                bag = slot("SortedBag()")
                body.append(f"{bag}.add({v}, w)")
                outputs.append(f"{bag}.{a.fn}()")
            else:
                if a.arg.nullable:
                    count = slot("0")
                    body.append(f"{count} += w")
                if a.fn == "count":
                    outputs.append(count)
                else:
                    total = slot("0")
                    body.append(f"{total} += {f'exact_float({v})' if exact else v} * w")
                    outputs.append(self._ratio(a.fn, total, count, a.arg.type))
            if not body:
                continue
            updates.append(f"  {v} = {g.gen(a.arg)}")
            if a.arg.nullable:
                updates.append(f"  if {v} is not None:")
                updates += [f"   {b}" for b in body]
            else:
                updates += [f"  {b}" for b in body]

        multi = len(node.keys) != 1
        key = g.key(node.keys) if node.keys else "()"
        prefix = "k" if multi else "(k,)"
        row = f"{prefix} + ({''.join(o + ', ' for o in outputs)})" if outputs else prefix
        fresh = "[" + ", ".join(["0", *init[1:]]) + "]"
        src = f"""
def new_state(w):
 return [{', '.join(init)}]
def output(k, s):
 return {row}
def kernel(d, groups):
 before = {{}}
 for r, w in d.items():
  k = {key}
  s = groups.get(k)
  if s is None:
   s = groups[k] = {fresh}
   before[k] = None
  elif k not in before:
   before[k] = output(k, s)
  s[0] += w
{chr(10).join(updates)}
 return before
"""
        self.kernel = g.compile(src, "kernel")
        self.output, self.new_state = g.env["output"], g.env["new_state"]

    @staticmethod
    def _ratio(fn: str, total: str, count: str, t: Type) -> str:
        """Final value of SUM or AVG from an exact integer total."""
        if fn == "sum":
            value = f"{total} / {_FLOAT_SHIFT}" if t == FLOAT else total
        else:
            unit = _FLOAT_SHIFT if t == FLOAT else 10**t.scale
            value = f"{total} / ({count} * {unit})"
        return f"({value} if {count} else None)"

    def initial(self):
        return {self.output((), self.groups[()]): 1} if self.is_global else {}

    def step(self, deltas):
        out: ZSet = {}
        groups = self.groups
        for k, old in self.kernel(deltas[0], groups).items():
            s = groups[k]
            if s[0] or self.is_global:
                new = self.output(k, s)
            else:
                new = None
                del groups[k]
            if old != new:
                if old is not None:
                    out[old] = -1
                if new is not None:
                    out[new] = 1
        return out

    def state_rows(self):
        total = 0
        for s in self.groups.values():
            total += 1
            for x in s[1:]:
                if isinstance(x, dict):
                    total += len(x)
                elif isinstance(x, SortedBag):
                    total += len(x.count)
        return total


def _add_item(bag: dict, v, w: int) -> None:
    n = bag.get(v, 0) + w
    if n:
        bag[v] = n
    else:
        del bag[v]


# --- ordering --------------------------------------------------------------


class Reversed:
    """Wrapper that inverts comparison, for ORDER BY <text> DESC."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        return other.v < self.v

    def __eq__(self, other):
        return self.v == other.v


def sort_key(columns, order):
    """Key function for ``order``, with all columns as tie-breakers.

    The tie-breakers make the top-k set a deterministic function of the table
    contents, so maintaining it and recomputing it give the same rows.
    """
    ordered = {i for i, _, _ in order}
    full = [*order, *((i, False, False) for i in range(len(columns)) if i not in ordered)]
    kinds = [columns[i][0].kind for i, _, _ in full]

    def key(row):
        out = []
        for (i, desc, nulls_first), kind in zip(full, kinds, strict=True):
            v = row[i]
            if v is None:
                out.append((0 if nulls_first else 2,))
            elif not desc:
                out.append((1, v))
            else:
                out.append((1, Reversed(v) if kind in ("str", "date") else -v))
        return tuple(out)

    return key


class TopKOp(Operator):
    def __init__(self, node: p.TopK):
        self.key = sort_key(node.columns, node.order)
        self.limit, self.offset = node.limit, node.offset
        self.weights: ZSet = {}
        self.ordered: list = []  # (sort key, row), ascending
        self.current: ZSet = {}

    def step(self, deltas):
        fresh = []
        for row, w in deltas[0].items():
            old = self.weights.get(row, 0)
            new = old + w
            entry = (self.key(row), row)
            if new:
                self.weights[row] = new
                if not old:
                    fresh.append(entry)
            else:
                del self.weights[row]
                del self.ordered[bisect_left(self.ordered, entry[0], key=lambda e: e[0])]
        if len(fresh) > 64:
            self.ordered += fresh
            self.ordered.sort(key=lambda e: e[0])
        else:
            for entry in fresh:
                insort(self.ordered, entry, key=lambda e: e[0])
        new_top = self._top()
        out = difference(new_top, self.current)
        self.current = new_top
        return out

    def _top(self) -> ZSet:
        out: ZSet = {}
        skip, left = self.offset, self.limit
        for _, row in self.ordered:
            if left <= 0:
                break
            w = self.weights[row]
            skipped = min(skip, w)
            skip -= skipped
            take = min(w - skipped, left)
            if take:
                out[row] = take
                left -= take
        return out

    def state_rows(self):
        return len(self.weights)
