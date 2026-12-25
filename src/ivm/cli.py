"""Command line: run a SQL script, or type statements interactively.

    ivm script.sql
    ivm
"""

from __future__ import annotations

import argparse
import sys

from sqlglot.errors import SqlglotError

from .database import Commit, Database
from .errors import IvmError
from .types import decode


def show(result, db: Database) -> str:
    """Render one statement result as text."""
    if isinstance(result, tuple):
        names, rows = result
        cells = [names, *[["NULL" if v is None else str(v) for v in r] for r in rows]]
        widths = [max(len(r[i]) for r in cells) for i in range(len(names))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()
                 for r in cells]  # fmt: skip
        lines.insert(1, "  ".join("-" * w for w in widths))
        return "\n".join([*lines, f"({len(rows)} rows)"])
    if isinstance(result, Commit):
        lines = [f"committed in {result.seconds * 1000:.3f} ms"]
        for name, change in result.changes.items():
            types = [c[0] for c in db.views[name].plan.columns]
            lines.append(f"  {name}:")
            for row, w in sorted(change.items(), key=lambda rw: rw[1])[:20]:
                values = ", ".join(str(decode(t, v)) for t, v in zip(types, row, strict=True))
                lines.append(f"    {w:+d}  ({values})")
            if len(change) > 20:
                lines.append(f"    ... {len(change) - 20} more")
        return "\n".join(lines)
    return str(result)


def run(db: Database, sql: str) -> bool:
    try:
        for result in db.execute(sql):
            print(show(result, db))
        return True
    except (IvmError, SqlglotError) as e:
        print(f"error: {e}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="ivm", description="SQL views kept up to date by deltas")
    a.add_argument("script", nargs="?", help="SQL file; omit for an interactive prompt")
    args = a.parse_args(argv)
    db = Database()
    if args.script:
        with open(args.script, encoding="utf-8") as f:
            return 0 if run(db, f.read()) else 1
    buffer = ""
    while True:
        try:
            buffer += input("ivm> " if not buffer else "...> ") + "\n"
        except EOFError:
            print()
            return 0
        if buffer.rstrip().endswith(";"):
            run(db, buffer)
            buffer = ""


if __name__ == "__main__":
    sys.exit(main())
