# Walkthrough

Notes for understanding the project well enough to explain and extend it. Read section 1 and 2
first, then run `ivm examples/reach.sql`, then read the code in the order of section 3.

## 1. The problem

A dashboard shows revenue by city. One order arrives. A normal database answers by scanning all
orders again. But the answer changed in one place: one city's total went up by one amount.

**Incremental view maintenance** computes the change to the answer from the change to the input. It
matters wherever results must be fresh and data changes a little at a time: dashboards, fraud rules,
feature pipelines, caches, permissions ("who can reach this document?"). Products built on it
include Materialize, Feldera, RisingWave and Snowflake's dynamic tables.

It is easy for `SUM` and gets hard quickly:

- Delete the row that holds the current `MIN`. What is the next one?
- Two tables change in the same transaction. Which pairs are new?
- A `LEFT JOIN` row had no partner and now has one. The NULL row must go.
- A recursive query over a graph with cycles. What is still reachable after a deletion?

## 2. The ideas

### Z-sets

A table is a map `row -> count`. A change is a map `row -> +n or -n`. They are the same type, so
`new table = old table + change`, and an UPDATE is `{old: -1, new: +1}`. Insert and delete stop being
separate cases: every rule below handles both.

### The contract

For an operator Q with total input I so far, a change dI must produce exactly
`Q(I + dI) - Q(I)`. If every operator obeys this, any circuit of them does too, because the output
change of one is a correct input change for the next. `tests/test_operators.py` checks this contract
directly on random data.

- **Linear** operators (filter, project, UNION ALL): `Q(I + dI) - Q(I) = Q(dI)`. No state.
- **Join** is bilinear, like multiplication: `(L+dL)(R+dR) - LR = dL*R + L*dR + dL*dR`. The code
  groups it as `dL*R + (L+dL)*dR`: probe the old right side with dL, add dL to the left index, probe
  the updated left index with dR. Order matters. Two planted bugs get it wrong, one counting `dL*dR`
  twice and one losing it, and the fuzzer finds both on the first seed.
- **Everything else** keeps state and emits "retract the old answer, insert the new one".

### Worked example

View: `SELECT city, SUM(amount) FROM orders JOIN customers USING (cust) GROUP BY city`.
State: customer 7 lives in Pune; Pune's total is 500. An order (cust 7, 40) arrives.

1. Join: `dL = {(7, 40): +1}`. Probe the customer index for 7. Output `{(Pune, 40): +1}`.
2. Aggregate: group Pune goes 500 -> 540. Output `{(Pune, 500): -1, (Pune, 540): +1}`.

Two hash lookups, however many orders exist.

### Recursion, the hardest part

Edges A->B, B->C, C->B. A reaches B and C. Delete A->B.

A maintainer that counts derivations sees that B has two (from A, and from C), so its count drops
to one. C still has one, from B. Neither reaches zero, so both stay: wrong.

The fix is to record the *iteration* at which each row is derived. B appears at iteration 0 from
A->B. C appears at iteration 1, from B at 0. The derivation of B through C happens at iteration 2.
Delete A->B and B's support at iteration 0 is gone; the change flows forward: C loses its support at
iteration 1, so B loses its support at iteration 2, and nothing is left. Support always comes from an
earlier iteration, so no cycle of support is possible.

In code, each change in the loop carries an iteration `t`:

- **Join** (`TimedJoin`): a row appearing at `t` joined with one appearing at `j` takes effect at
  `max(t, j)`. That can be a *later* iteration than the one running, so results are queued.
- **Distinct** (`TimedDistinct`): each row has a history such as `{0: +1, 2: +1}`. When it changes,
  compare "present from when?" before and after, and emit the difference at each iteration.
- **Feedback**: output at `t` re-enters the loop at `t + 1`.

The loop handles iterations in increasing order until the queue is empty.

## 3. File-by-file tour

Read in this order.

| File | What to look at |
|---|---|
| `src/ivm/zset.py` | `add_into` and `difference`: the whole algebra in a few lines |
| `src/ivm/operators.py` | `JoinOp.step` for the bilinear rule; `AggregateOp.step` for retract/insert; `SortedBag` for MIN/MAX |
| `src/ivm/recursion.py` | module docstring, then `TimedDistinct.process`, then `RecurseOp.step` |
| `src/ivm/circuit.py` | `add`: how a new view is loaded and shares existing operators; `step`: one transaction |
| `src/ivm/types.py` | why decimals are integers |
| `src/ivm/expr.py` | typed expressions, NULL handling, and generating Python source |
| `src/ivm/plan.py` | plan nodes; `prune` (drop unused columns) and `fuse` (merge projections) |
| `src/ivm/binder.py` | names and types; `AggregateBinder` maps SELECT items onto the grouped row |
| `src/ivm/planner.py` | `matched_rows` and `anti_join`, then `_scalar` for correlated subqueries |
| `src/ivm/stats.py` | row estimates and `join_order` |
| `src/ivm/database.py` | catalog, atomic `apply`, constraints, SQL statements |
| `src/ivm/server.py`, `cli.py` | thin layers over `Database` |
| `harness/fuzz.py` | random SQL and random transactions compared with DuckDB |
| `harness/mutants.py` | planted bugs; each entry is a one-line lesson in what can go wrong |
| `harness/tpch.py` | loader and the order-replacement workload |

### One transaction, end to end

`Database.apply` receives `{table: change}`. It first checks constraints without modifying anything.
`Circuit.step` then visits operators in topological order; each gets its inputs' changes and produces
its own; operators with no input change are skipped. The root's change is added to the stored view
and passed to subscribers. Last, the base tables and key indexes are updated.

## 4. Design decisions

**Changes in, changes out, versus rerunning on affected partitions.** Many warehouses recompute
affected partitions. That is simpler but the cost depends on partition size. Row-level deltas cost
in proportion to the change, and pay for it in memory.

**Generated Python instead of an interpreter.** Each operator builds its loop as source text with the
expressions inlined, then compiles it. Walking an expression tree per row would add several function
calls per value. The alternative, vectorised NumPy batches, suits large changes but has high fixed
cost for a 10-row change, which is the case this engine is for.

**No special operators for outer joins and subqueries.** `anti = all - matching` is built from join,
distinct and subtraction. Fewer rules means fewer places to be wrong. The cost is extra state: a
dedicated outer-join operator could reuse the join's own index.

**EXISTS with a non-equality condition.** With only equalities, matching depends on the key, so a set
of keys is enough. With `a.k = b.k AND a.x <> b.x` it depends on the whole row, so `matched_rows`
collects distinct matching rows and joins them back. TPC-H Q21 needs this.

**Exact arithmetic.** With floats, `(s + x) - x` may differ from `s`. In a maintained SUM those errors
accumulate and never leave. Every double is an integer times a power of two no smaller than 2^-1074,
so multiplying by 2^1074 gives an exact integer. It costs big-integer additions for DOUBLE columns.

**Structural sharing.** Plan nodes compare by structure, so the circuit is a dictionary from plan to
operator and equal sub-plans of two views meet automatically. The measurement was sobering: across
the TPC-H queries it saves 23 of 277 operators and no state. Real systems share the *index* on a
table between differently shaped queries, which would help more.

**Failure handling.** If an operator raises half way through, its state may be partly updated. The
engine refuses further use rather than risk serving a wrong answer. A production system would restore
a checkpoint.

**Join order from sampled statistics.** `join_order` tries all left-deep orders with dynamic
programming over subsets, minimising the total size of intermediate results, because those are the
rows held in memory and touched per change. The order is never revised, which is a real limitation.

## 5. The evaluation

**Fuzzing** (`reports/fuzz.json`). For each seed: a random query, then ten random transactions, with
DuckDB recomputing the answer after each. Small value ranges make collisions, duplicates and NULLs
common. The report lists how often each SQL feature occurred, which guards against a fuzzer that
passes because it only tests easy queries.

**What fuzzing found during development:**

1. `NOT LIKE` was treated as `LIKE`: the parser library stores the negation as a flag that the binder
   ignored. A real bug, now handled for all predicates.
2. `g JOIN g` inside a recursive query disagreed with DuckDB. DuckDB joins only the newest rows with
   each other, which is not the least fixed point. The fuzzer now gives DuckDB an equivalent linear
   query.
3. `15.125` against `15.13`: DuckDB rounds when a merged decimal type would need more than 38 digits.

So an oracle disagreement is a question, not a verdict. Two of three were not engine bugs.

**Mutation testing** (`reports/mutation.json`). "Zero mismatches" is only evidence if the test would
notice a bug. Sixteen plausible bugs are planted one at a time; each must produce a *wrong answer*
within 1,500 seeds. Crashes do not count. The rarest took 343 seeds (correlated COUNT over no rows).

**TPC-H** (`reports/tpch_sf0.1.json`). Read `maintain_ms` against `duckdb_1_thread_ms`. Three points
about fairness:

- DuckDB is compiled, vectorised C++; this is Python. Large batches show that gap, small ones show
  the difference in algorithm.
- Q2, Q11 and Q16 do not read orders or line items. Under the standard workload their maintenance
  would be a no-op with an infinite-looking speedup, so they get partsupp updates instead.
- The first version of the workload copied *current* orders when making new ones. Over many batches a
  few orders took over, creating ties at a LIMIT boundary. It now copies original orders.

**Flights** (`reports/recursion.json`). Closing a busy airport is slower than a random one (0.209 ms
against 0.0246 ms) because hundreds of routes change. In the all-pairs view one airport can remove
over a thousand rows, so its advantage is smallest: cost follows the size of the change.

## 6. Interview questions

**1. What is incremental view maintenance?**
Computing the change to a query's result from the change to its input. Cost depends on the change,
not on the table size.

**2. What is a Z-set and why use one?**
A map from row to integer weight. Tables and changes become the same type with addition and negation,
so inserts, deletes and updates share one code path.

**3. Derive the join rule.**
Join distributes over addition, so `(L+dL)(R+dR) - LR = dL*R + L*dR + dL*dR`, grouped as
`dL*R + (L+dL)*dR`. Use old R for the first term and new L for the second.

**4. Why is MIN harder than SUM?**
SUM has an inverse: subtract the deleted value. MIN does not; after deleting the minimum you need the
next smallest, so all values of the group are kept in order.

**5. Why does counting fail for recursive queries?**
Rows on a cycle support each other, so counts never reach zero after the outside support is deleted.
On the flight network this gives a wrong answer for 5 of 150 random closures.

**6. How do you fix that?**
Store the iteration at which each row is derived. Support must come from an earlier iteration, so it
cannot be circular. An alternative is DRed: delete everything possibly affected, then rederive what
still has support. It is simpler but can delete and restore far more than really changes.

**7. Why is a join result placed at `max(t, j)`?**
Both rows must exist for the pair to exist. If one appears at iteration 1 and the other at 3, the pair
appears at 3.

**8. How are correlated subqueries handled?**
They are decorrelated. A correlated scalar aggregate becomes GROUP BY the correlation key plus a left
join. EXISTS becomes a semi-join. Without this, each outer row would need its own query.

**9. What is the "count bug"?**
When a correlated `COUNT` becomes a join, outer rows with no matches have no group, so they would get
NULL. The right answer is 0. The planner fills in per-aggregate defaults.

**10. Why does `NOT IN` need care?**
If the subquery returns a NULL, `x NOT IN (...)` is never true. The planner tracks "is the subquery
empty" and "does it contain a NULL" as two booleans joined to each row.

**11. When is this slower than recomputing?**
For large changes: near 10,000 rows here, about 1% of the data. Also when a small change alters an
input every row depends on, such as a comparison with a global average (Q11).

**12. How do you know it is correct?**
Differential fuzzing against DuckDB, property tests of each operator's contract, all 22 TPC-H queries,
and mutation testing to show those checks detect bugs.

**13. How would you make it durable?**
Log each transaction before applying it, and periodically save operator state. On restart, load the
last checkpoint and replay the log. Operators are deterministic, so replay gives the same state.

**14. How would you scale it out?**
Partition each stateful operator by its key and send each change to the owner of its key. A
transaction completes when all partitions have finished it, tracked with timestamps or watermarks.

**15. What would you improve first?**
Share indexes between views, since join state dominates memory. Then a sorted index for comparisons
with a global aggregate, so only rows between the old and new threshold are revisited.

## 7. Further study

- Budiu et al., *DBSP: Automatic Incremental View Maintenance for Rich Query Languages*, VLDB 2023:
  https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf
- McSherry et al., *Differential Dataflow*, CIDR 2013:
  https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf
- Gupta, Mumick, Subrahmanian, *Maintaining Views Incrementally*, SIGMOD 1993 (counting and DRed):
  https://doi.org/10.1145/170035.170066
- Neumann and Kemper, *Unnesting Arbitrary Queries*, BTW 2015:
  https://dl.gi.de/handle/20.500.12116/2418
- Koch et al., *DBToaster: Higher-order Delta Processing*, VLDB Journal 2014:
  https://doi.org/10.1007/s00778-013-0348-4
- TPC-H specification: https://www.tpc.org/tpch/

Exercises, easiest first: add `STDDEV` (which running totals does it need?); support `EXCEPT ALL`;
write a dedicated outer-join operator and measure the state saved; share one index between two joins
on the same table and key.
