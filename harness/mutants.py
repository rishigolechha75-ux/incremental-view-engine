"""Mutation testing: is the fuzzer able to notice a broken maintenance rule?

Each mutant is a small source edit that introduces a plausible bug. A mutant is
"caught" only if some fuzz seed produces a wrong answer. Seeds on which the
mutant crashes are counted separately and do not qualify, since a crash would
say little about how sensitive the comparison is.

    python -m harness.mutants
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from multiprocessing import get_context
from pathlib import Path

import ivm

# name -> (module, original source, broken source, what it means)
MUTANTS = {
    "join_uses_new_state": (
        "operators",
        "        if dl:\n"
        "            self.probe_left(dl, self.right, out)  # dL x R (R before this step)\n"
        "            self.put_left(dl, self.left)\n"
        "        if dr:\n"
        "            self.probe_right(dr, self.left, out)  # (L + dL) x dR\n"
        "            self.put_right(dr, self.right)\n",
        "        self.put_left(dl, self.left)\n"
        "        self.put_right(dr, self.right)\n"
        "        self.probe_left(dl, self.right, out)\n"
        "        self.probe_right(dr, self.left, out)\n",
        "both join terms see the new state, so dL x dR is counted twice",
    ),
    "join_drops_cross_term": (
        "operators",
        "            self.put_left(dl, self.left)\n        if dr:\n"
        "            self.probe_right(dr, self.left, out)  # (L + dL) x dR\n",
        "        if dr:\n            self.probe_right(dr, self.left, out)\n        if dl:\n"
        "            self.put_left(dl, self.left)\n        if dr:\n",
        "both join terms see the old state, so dL x dR is lost",
    ),
    "null_keys_match": (
        "operators",
        "if null_safe or not any(k.nullable for k in keys):",
        "if True:",
        "NULL = NULL matches in joins",
    ),
    "distinct_emits_every_insert": (
        "operators", "if old <= 0 < new:", "if new > old:",
        "DISTINCT emits a row again when a duplicate arrives",
    ),
    "distinct_forgets_retraction": (
        "operators", "elif new <= 0 < old:", "elif False:",
        "DISTINCT never removes a row",
    ),
    "min_not_recomputed": (
        "operators",
        "            self._merge()\n            del self.items[bisect_left(self.items, v)]",
        "            self._merge()",
        "MIN/MAX keep a deleted value",
    ),
    "empty_group_kept": (
        "operators", "if s[0] or self.is_global:", "if True:",
        "a group survives after its last row is deleted",
    ),
    "sum_ignores_weight": (
        "operators", "f'exact_float({v})' if exact else v} * w\"",
        "f'exact_float({v})' if exact else v} * (1 if w > 0 else -1)\"",
        "SUM counts duplicate rows in one change only once",
    ),
    "topk_no_refill": (
        "operators", "        new_top = self._top()\n",
        "        new_top = self._top()\n"
        "        if any(w < 0 for w in deltas[0].values()):\n"
        "            new_top = {r: w for r, w in new_top.items() if r in self.current}\n",
        "a deletion does not pull the next row into the top k",
    ),
    "recursion_ignores_iterations": (
        "recursion", "out = outs[t if t > j else j]", "out = outs[t]",
        "a join in a loop emits at the current iteration, not the later of the two",
    ),
    "recursion_no_future_retraction": (
        "recursion", "for i in old.keys() | new.keys():",
        "for i in (i for i in old.keys() | new.keys() if i <= t):",
        "a change to a row's history does not correct later iterations",
    ),
    "anti_join_ignores_residual": (
        "planner", "    if not rest:\n        keys", "    if True:\n        keys",
        "EXISTS and outer joins drop non-equality conditions",
    ),
    "not_in_ignores_nulls": (
        "planner", "if not value.nullable and not item.nullable:", "if True:",
        "NOT IN treats NULL like an ordinary value",
    ),
    "count_bug": (
        "planner", 'x.lit(0, x.INT) if a.fn == "count" else', "",
        "correlated COUNT over no rows gives NULL instead of 0",
    ),
    "where_pushed_below_full_join": (
        "planner", 'if not any(k in ("RIGHT", "FULL") for k in outer_later[n:]):', "if True:",
        "WHERE is applied before a RIGHT or FULL join",
    ),
    "shared_state_loaded_twice": (
        "circuit", "mine = self.vertices.setdefault(node, vertex)",
        "mine = self.vertices[node] = vertex if len(node.children) < 2 else "
        "self._make(node)",
        "new join operators start empty instead of loaded with existing rows",
    ),
}  # fmt: skip


def install(name: str) -> None:
    """Load the engine in this process with one source edit applied."""
    module, original, broken, _ = MUTANTS[name]
    path = Path(ivm.__file__).parent / f"{module}.py"
    source = path.read_text()
    if source.count(original) != 1:
        raise RuntimeError(f"mutant {name} no longer matches {module}.py")
    for loaded in [m for m in sys.modules if m.split(".")[0] in ("ivm", "harness")]:
        del sys.modules[loaded]
    full = f"ivm.{module}"

    class Finder:
        @staticmethod
        def find_spec(fullname, _path, _target=None):
            if fullname == full:
                return util.spec_from_loader(fullname, Loader, origin=str(path))
            return None

    class Loader:
        @staticmethod
        def create_module(_spec):
            return None

        @staticmethod
        def exec_module(mod):
            exec(compile(source.replace(original, broken), str(path), "exec"), mod.__dict__)

    sys.meta_path.insert(0, Finder)


def _hunt(name: str | None, limit: int) -> tuple[int | None, int]:
    """Returns (seeds until the first wrong answer, crashes seen on the way)."""
    if name is not None:
        install(name)
    from harness.fuzz import run_seed

    crashes = 0
    for seed in range(limit):
        status = run_seed(seed, transactions=8)[0]
        if status == "mismatch":
            return seed + 1, crashes
        crashes += status == "error"
    return None, crashes


def seeds_until_caught(name: str, limit: int) -> int | None:
    """Run in a fresh process, so the edited module cannot leak into this one."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(_hunt, name, limit).result()[0]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--limit", type=int, default=3000)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    workers = max(1, (os.cpu_count() or 2) - 2)
    names: list[str | None] = [None, *MUTANTS]
    context = get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, max_tasks_per_child=1) as pool:
        found = list(pool.map(_hunt, names, [args.limit] * len(names)))
    control, results = found[0], dict(zip(MUTANTS, found[1:], strict=True))
    report = {
        "limit_seeds": args.limit,
        "unmodified_engine_failures": control[1] + (control[0] is not None),
        "caught": sum(seeds is not None for seeds, _ in results.values()),
        "total": len(results),
        "mutants": {
            n: {"meaning": MUTANTS[n][3], "seeds_until_caught": seeds, "crashes_before": crashes}
            for n, (seeds, crashes) in results.items()
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if control == (None, 0) and report["caught"] == report["total"] else 1)


if __name__ == "__main__":
    main()
