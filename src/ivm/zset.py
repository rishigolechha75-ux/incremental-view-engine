"""Z-sets: collections whose rows carry an integer weight.

A Z-set is stored as a plain ``dict`` from row (a tuple) to non-zero weight.
A table is a Z-set whose weights are all positive (the multiplicity of each
row). A *change* to a table is also a Z-set: +1 means "insert one copy" and
-1 means "delete one copy". Because both are the same type, and because Z-sets
form an abelian group under addition, "new state = old state + change" is just
``add_into(state, change)``.
"""

from __future__ import annotations

from collections.abc import Iterable

ZSet = dict  # dict[tuple, int]; an alias, so kernels can use raw dict operations


def add_into(target: ZSet, delta: ZSet) -> ZSet:
    """Add ``delta`` to ``target`` in place, dropping rows that reach weight 0."""
    get = target.get
    for row, w in delta.items():
        n = get(row, 0) + w
        if n:
            target[row] = n
        else:
            del target[row]
    return target


def add_row(target: ZSet, row: tuple, w: int) -> None:
    n = target.get(row, 0) + w
    if n:
        target[row] = n
    elif row in target:
        del target[row]


def negate(z: ZSet) -> ZSet:
    return {row: -w for row, w in z.items()}


def difference(new: ZSet, old: ZSet) -> ZSet:
    """Return the change that turns ``old`` into ``new``."""
    out = {}
    for row, w in new.items():
        d = w - old.get(row, 0)
        if d:
            out[row] = d
    for row, w in old.items():
        if row not in new:
            out[row] = -w
    return out


def from_rows(rows: Iterable[tuple]) -> ZSet:
    out: ZSet = {}
    for row in rows:
        out[row] = out.get(row, 0) + 1
    return out


def to_rows(z: ZSet) -> list[tuple]:
    """Expand a Z-set with positive weights into a list with duplicates."""
    out = []
    for row, w in z.items():
        if w < 0:
            raise ValueError(f"row {row} has negative multiplicity {w}")
        out.extend([row] * w)
    return out
