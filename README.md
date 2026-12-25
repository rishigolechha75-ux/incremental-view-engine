# incremental-view-engine

A SQL engine that keeps query results up to date by processing only what changed. Define a view
once; after every transaction the engine computes the change to the answer from the change to the
tables, instead of running the query again. It supports joins, outer joins, aggregates, top-k,
subqueries and recursive queries, including deletions from cyclic data.

The design follows DBSP and differential dataflow, the theory behind Feldera and Materialize. The
operators, the planner and the incremental recursion are written from scratch in Python; only SQL
parsing uses a library (sqlglot). Every answer is checked against DuckDB.

## Results

Measured on an Apple M5 laptop, Python 3.12, DuckDB 2.0.1. All numbers come from the files in
`reports/`.

**Correctness**

| Check | Result |
|---|---|
| Random queries x random transactions, compared with DuckDB | 12,000 queries, 132,000 comparisons, 0 mismatches |
| TPC-H queries supported, and correct after updates | 22 of 22 (scale factors 0.01 and 0.1) |
| Bugs planted in the engine that the fuzzer exposes as wrong answers | 16 of 16 |

**Latency**, TPC-H scale factor 0.1 (866,602 rows), geometric mean over the 22 queries. DuckDB
rerunning the query takes 2.93 ms on one thread and 2.47 ms on all threads.

| Rows changed per transaction | Maintain the view | Speedup over DuckDB (1 thread) | Queries where maintaining is faster |
|---|---|---|---|
| 10 | 0.0057 ms | 511.61x | 22 of 22 |
| 100 | 0.0365 ms | 80.45x | 22 of 22 |
| 1,000 | 0.284 ms | 10.32x | 22 of 22 |
| 10,002 | 3.14 ms | 0.93x | 9 of 22 |
| 100,065 | 41.9 ms | 0.07x | 0 of 22 |

![Latency by transaction size](docs/latency.png)

Maintenance wins while changes are small and loses for bulk changes, where a vectorised engine
rescanning everything is faster than Python touching each changed row. The break-even point here is
near 10,000 rows, about 1% of the data. The advantage grows with table size: at one tenth of the
data (scale factor 0.01) the 1,000-row speedup is 4.32x rather than 10.32x, because DuckDB has less
to scan while the maintenance work is similar.

**Recursion**, on the real airline network (OpenFlights, 37,041 airport pairs). Each trial closes an
airport by deleting all its routes, then reopens it.

| View | Closures | Median update | DuckDB rerun | Speedup | Mismatches |
|---|---|---|---|---|---|
| Reachable from Mumbai, random airports closed | 150 | 0.0246 ms | 1.83 ms | 74.6x | 0 |
| Reachable from Mumbai, 50 busiest airports closed | 50 | 0.209 ms | 1.88 ms | 9.0x | 0 |
| All connected pairs in India, every airport closed | 71 | 0.383 ms | 1.22 ms | 3.2x | 0 |

The usual shortcut, counting how many ways each row was derived, gives a wrong answer for 5 of the
150 random closures and 6 of the 50 busiest: airports that only support each other stay "reachable"
after the last flight in is gone.

## Architecture

```
  SQL text
     |  sqlglot parser
     v
  binder ........ names, types, NULL rules                       binder.py, types.py
     v
  planner ....... subqueries and outer joins become joins;       planner.py, stats.py
     |            join order by dynamic programming
     v
  rewrites ...... drop unused columns, fuse filters into joins   plan.py
     v
  circuit ....... one operator per plan node, shared by views    circuit.py
     |
     |   table changes (row -> +1 / -1)
     |        |
     |        v
     |   Scan -> Join -> Aggregate -> TopK --> change to the view --> subscribers
     |            |          |          |
     |          both       totals     sorted      state kept between
     |          inputs     per group  rows        transactions
     |          hashed
     |
     +-- Recurse: a loop whose changes are stamped with the iteration   recursion.py
                  they belong to
```

## How it works

**Changes are data.** A table is a map from row to count. A change is the same kind of map with
negative counts allowed, so an update is `{old row: -1, new row: +1}`.

**Each operator has a delta rule.**

| Operator | Output change | State kept |
|---|---|---|
| Filter, projection, UNION ALL | the operator applied to the change | none |
| Join | `dL x R + (L + dL) x dR` | both inputs, hashed on the key |
| DISTINCT | rows whose count crosses zero | count per row |
| GROUP BY | old group row out, new group row in | totals; sorted values for MIN and MAX |
| ORDER BY ... LIMIT | difference between old and new top k | all rows, sorted |

**Everything else is composed from these.** `NOT EXISTS` is "all rows minus the rows that match";
`LEFT JOIN` is the inner join plus the unmatched rows padded with NULL. No special rules needed.

**Recursion remembers when.** Each derived row records the loop iteration at which it appeared.
Support can only come from an earlier iteration, so a cycle cannot keep itself alive after its
entry point is deleted.

**Sums are exact.** Decimals are scaled integers, and doubles are summed as exact integers. After
200,000 random inserts and deletes the maintained sum has error 0.0; a running float total is off
by 2.9e-06.

## Setup

Python 3.12 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

## Use

```bash
ivm examples/reach.sql     # run a script; commits print the change to each view
ivm                        # interactive prompt
```

```python
from ivm import Database

db = Database()
db.execute("CREATE TABLE orders (id BIGINT PRIMARY KEY, city VARCHAR, amount DECIMAL(10,2))")
db.create_view("by_city", "SELECT city, SUM(amount) AS total FROM orders GROUP BY city")
db.subscribe("by_city", print)   # called with [(row, +1 or -1), ...]
db.insert("orders", [(1, "Pune", "120.50"), (2, "Pune", "30")])
db.read("by_city")
```

The demo shows the airline network on a map. Clicking an airport closes it and four views update;
"Recompute and compare" evaluates them from scratch and checks that they agree.

![Closing Anchorage cuts off 80 other airports](docs/demo_light.jpg)

The page follows the system theme; see the [dark version](docs/demo_dark.jpg).

```bash
uvicorn ivm.server:app --port 8321     # then open http://localhost:8321
```

Or `docker build -t ivm . && docker run -p 8321:8321 ivm`.

## Tests and benchmarks

```bash
pytest                                                      # 62 tests
python -m harness.fuzz --queries 12000 --transactions 10 --start 100000
python -m harness.mutants --limit 1500                      # planted bugs
python -m benchmarks.bench_tpch --scale 0.1                 # about 30 s; try --scale 1 for full size
python -m benchmarks.bench_recursion
python -m benchmarks.bench_state
python -m benchmarks.charts
```

Scale factor 1 is about 8.7 million rows and has not been run here; expect it to need tens of
gigabytes of memory in Python.

## Project structure

```
src/ivm/          engine, command line, demo server and page
harness/          DuckDB comparison, query fuzzer, planted bugs, TPC-H loader
benchmarks/       scripts that write reports/ and docs/
tests/            unit, property-based and differential tests
examples/         SQL script for the command line
```

## Data

- TPC-H tables are synthetic, generated locally by DuckDB's `tpch` extension.
- Airports and routes are from [OpenFlights](https://github.com/jpatokal/openflights), Open Database
  License 1.0. They are downloaded on first use and not stored in this repository. The route data is
  historical, so it does not describe current flights.

## Limitations

- **In memory, single process, single writer.** There is no log or checkpoint; restarting means
  loading the tables and views again.
- **Views use memory.** The 22 TPC-H views hold 10.0 million rows of state between them for 0.87
  million base rows. Joins store both inputs.
- **Little sharing between different queries.** Identical sub-queries share operators, but across
  the 22 TPC-H views this saved 23 operators of 277 and no state, since their joins all differ.
- **Some queries are inherently hard to maintain.** Comparing every row with a global aggregate
  (Q11) means a change to the aggregate rechecks every row, and Q17 has the same problem within each
  part. They gain only 1.9x and 1.4x at 1,000 changed rows.
- **Not supported:** window functions, subqueries inside OR, recursion through negation or
  aggregation, EXCEPT ALL / INTERSECT ALL, NATURAL and USING joins. These raise an error.
- **Decimals have no digit limit.** DuckDB rounds some values when a merged type would exceed 38
  digits; this engine keeps them exact. The fuzzer casts sums to avoid that case.
- Join order is fixed when the view is created, using the table contents at that moment.
- Benchmark timings exclude applying the change to the base tables, for both engines, and freeze
  Python's garbage collector after loading.
