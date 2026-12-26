# incremental-view-engine

A SQL engine that keeps query results up to date without rerunning the query. You define a view
once. After each transaction, the engine looks only at the rows that changed and works out what that
does to the answer.

![Closing Anchorage cuts off 80 other airports](docs/demo_light.jpg)

The demo runs on 66,933 real airline routes. Click an airport to close it, and a recursive query
works out which others can no longer be reached from Mumbai. Closing Anchorage strands 80 of them. In
the run pictured, updating all four views took 0.87 ms, and computing them from scratch took 102.5 ms.

The ideas come from two papers, DBSP and Differential Dataflow. sqlglot parses the SQL; everything
after that is written here, in Python.

## Try it

You need Python 3.12 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .

uvicorn ivm.server:app --port 8321     # the demo, at http://localhost:8321
ivm examples/reach.sql                 # or run a SQL script
```

From Python:

```python
from ivm import Database

db = Database()
db.execute("CREATE TABLE orders (id BIGINT PRIMARY KEY, city VARCHAR, amount DECIMAL(10,2))")
db.create_view("by_city", "SELECT city, SUM(amount) AS total FROM orders GROUP BY city")
db.subscribe("by_city", print)   # called with [(row, +1 or -1), ...]
db.insert("orders", [(1, "Pune", "120.50"), (2, "Pune", "30")])
db.read("by_city")
```

It handles joins (including outer joins), GROUP BY, DISTINCT, ORDER BY with LIMIT, subqueries, set
operations and `WITH RECURSIVE`.

## How it works

A change to a table is stored as rows with a count: +1 for an insert, -1 for a delete, and one of
each for an update. Every step of a query takes changes in and passes changes on.

Filters need no memory. A join keeps both of its inputs in hash tables, so a new order only has to
look up its own customer. A GROUP BY keeps a total per group, takes out the old row and puts in the
new one. `NOT EXISTS` and outer joins are built from the same few pieces.

Recursion was the hard part. Say A flies to B, and B and C fly to each other. Remove the flight from
A, and B and C should both drop out of A's list. If you only count the ways each airport was reached,
they never do, because each still counts the other. So every row also remembers which round of the
recursion it appeared in, and can only be supported by an earlier round.

[WALKTHROUGH.md](WALKTHROUGH.md) goes through this properly.

## Is it right?

DuckDB answers the same queries from scratch, and the results have to match.

- A generator writes random queries and random transactions. The last run was 12,000 queries, checked
  132,000 times, with no differences.
- All 22 TPC-H queries work, and still match after updates.
- `harness/mutants.py` breaks the engine on purpose in 16 ways. The generator finds a wrong answer
  for every one, though the best hidden took 343 queries.

The random queries paid off early: `NOT LIKE` was being treated as `LIKE`.

```bash
pytest                                                                     # 63 tests
python -m harness.fuzz --queries 12000 --transactions 10 --start 100000
python -m harness.mutants --limit 1500
```

## Is it fast?

For small changes, yes. For big ones, no. This is the average (geometric mean) over the 22 TPC-H
queries with 866,602 rows of data, on an Apple M5. Running a query again in DuckDB takes 2.93 ms on
one thread.

| Rows changed | Time to update | Compared with DuckDB |
|---|---|---|
| 10 | 0.0057 ms | 512x faster |
| 100 | 0.0365 ms | 80x faster |
| 1,000 | 0.284 ms | 10x faster |
| 10,002 | 3.14 ms | about the same |
| 100,065 | 41.9 ms | 14x slower |

![Update time against the size of the change](docs/latency.png)

DuckDB is very good at reading a whole table, so once about 1% of the data changes there's no point
doing it this way. [Per-query results](docs/per_query.png) vary a lot: at 1,000 rows, Q19 is 58x
faster and Q17 only 1.4x.

On the flight network, closing a random airport updates the "reachable from Mumbai" list in 0.025 ms,
against 1.83 ms in DuckDB. The simpler counting method gave a wrong list for 5 of the 150 airports
tried.

These times leave out writing the change to the tables themselves, and Python's garbage collector is
told to ignore the loaded data. The raw numbers are in `reports/`.

```bash
python -m benchmarks.bench_tpch --scale 0.1       # about 30 seconds
python -m benchmarks.bench_recursion
python -m benchmarks.bench_state
python -m benchmarks.charts
```

## What's missing

- Everything is in memory. Restart it and the data has to be loaded again.
- It uses a lot of that memory. Views for all 22 TPC-H queries keep about 10 million rows between
  them, for 0.87 million rows of data.
- Views share work only where parts of their queries are identical. For TPC-H that hardly ever
  happens, and it saved no memory at all.
- No window functions, no subqueries inside `OR`, no `EXCEPT ALL` or `INTERSECT ALL`, and no
  `USING` or `NATURAL` joins. You get an error, not a wrong answer.
- Recursion can't go through `NOT EXISTS` or an aggregate.
- The join order is picked when the view is created and never revisited.

## Finding your way around

Start with `src/ivm/operators.py`, then `recursion.py`.

| | |
|---|---|
| `src/ivm/binder.py`, `planner.py`, `stats.py` | SQL to a query plan |
| `src/ivm/plan.py`, `expr.py` | the plan, and turning expressions into Python code |
| `src/ivm/operators.py`, `recursion.py` | how each step handles a change |
| `src/ivm/circuit.py`, `database.py` | running a transaction through the views |
| `src/ivm/server.py`, `static/` | the demo |
| `harness/` | random queries, deliberate bugs, TPC-H |
| `benchmarks/` | everything in `reports/` and `docs/` |

The airports and routes come from [OpenFlights](https://github.com/jpatokal/openflights) (Open
Database License) and are downloaded the first time they're needed. They're several years old, so
don't plan a trip with them. The TPC-H data is generated by DuckDB.

MIT licensed.
