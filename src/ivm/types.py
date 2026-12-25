"""SQL types and the conversion between Python values and stored values.

DECIMAL(p, s) values are stored as integers scaled by 10**s. That matters for
incremental sums: with binary floats, adding x and later subtracting it does
not always return to the starting value, so a maintained SUM would slowly
drift away from the recomputed one. Integers are exact.
"""

from __future__ import annotations

import datetime as dt
from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple

from .errors import BindError, ConstraintError, Unsupported


class Type(NamedTuple):
    kind: str  # int, dec, float, str, date, bool, null
    scale: int = 0

    def __str__(self) -> str:
        return f"dec({self.scale})" if self.kind == "dec" else self.kind


INT, FLOAT, STR = Type("int"), Type("float"), Type("str")
DATE, BOOL, NULL = Type("date"), Type("bool"), Type("null")


def dec(scale: int) -> Type:
    return Type("dec", scale)


_NAMES = {
    "TINYINT": INT, "SMALLINT": INT, "INT": INT, "BIGINT": INT,
    "FLOAT": FLOAT, "DOUBLE": FLOAT,
    "TEXT": STR, "VARCHAR": STR, "CHAR": STR, "NVARCHAR": STR,
    "DATE": DATE, "BOOLEAN": BOOL,
}  # fmt: skip


def from_sqlglot(node) -> Type:
    """Translate a sqlglot DataType node."""
    name = node.this.name if hasattr(node.this, "name") else str(node.this)
    if name in ("DECIMAL", "NUMERIC"):
        params = [int(p.name) for p in node.expressions]
        return dec(params[1] if len(params) > 1 else (0 if params else 3))
    if name in _NAMES:
        return _NAMES[name]
    raise Unsupported(f"type {name}")


def unify(a: Type, b: Type) -> Type:
    """The common type two operands are converted to before comparing or merging."""
    if a == b or b.kind == "null":
        return a
    if a.kind == "null":
        return b
    kinds = {a.kind, b.kind}
    if kinds <= {"int", "dec", "float"}:
        return FLOAT if "float" in kinds else dec(max(a.scale, b.scale))
    raise BindError(f"cannot combine types {a} and {b}")


def encode(t: Type, value, column: str = "value"):
    """Convert a user-supplied Python value to its stored form."""
    if value is None:
        return None
    try:
        match t.kind:
            case "int":
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError("not a whole number")
                return int(value)
            case "dec":
                if isinstance(value, float):
                    value = repr(value)
                q = Decimal(value).scaleb(t.scale).quantize(Decimal(1), rounding=ROUND_HALF_UP)
                return int(q)
            case "float":
                v = float(value)
                if v != v or v in (float("inf"), float("-inf")):
                    raise ValueError("NaN and infinity cannot be stored")
                return v + 0.0  # turns -0.0 into 0.0, so equal values are one key
            case "str":
                return str(value)
            case "date":
                if isinstance(value, dt.datetime):
                    return value.date()
                return value if isinstance(value, dt.date) else dt.date.fromisoformat(value)
            case "bool":
                return bool(value)
    except (ValueError, ArithmeticError, TypeError) as e:
        raise ConstraintError(f"bad {t} for {column}: {value!r} ({e})") from None
    return value


def decode(t: Type, value):
    """Convert a stored value back to the natural Python value."""
    if value is None or t.kind != "dec":
        return value
    return Decimal(value).scaleb(-t.scale)
