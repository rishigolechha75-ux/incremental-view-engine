# How it works

Longer notes on the parts that aren't obvious from the code.

## Changes as data

A table is a dict from row to count. A change is the same kind of dict, except counts can be
negative. An update is `{old row: -1, new row: +1}`. Applying a change is addition, so inserts,
deletes and updates all go through the same code. The papers call this a Z-set.

Every operator has one job: given a change to its input, return exactly the change to its output. If
each one gets that right, so does any query built from them. `tests/test_operators.py` checks this
for each operator on random data.

## One order, all the way through

```sql
SELECT c.city, SUM(o.amount) FROM orders o JOIN customers c ON o.cust = c.cust GROUP BY c.city
```

Customer 7 is in Pune, and Pune's total is 500. An order for 40 from customer 7 arrives.

1. The join gets `{(7, 40): +1}`, looks up 7 in its table of customers, and passes on
   `{(Pune, 40): +1}`.
2. The GROUP BY adds 40 to Pune and passes on `{(Pune, 500): -1, (Pune, 540): +1}`.

That's two dict lookups, however many orders there are.

## When both sides of a join change

If L becomes L + dL and R becomes R + dR, the new pairs are

    dL x R  +  L x dR  +  dL x dR

The last term is easy to lose or to count twice. `JoinOp.step` avoids both by doing things in order:
match dL against the old R, add dL to L, then match dR against the new L.

## Deleting the minimum

A sum can be undone by subtracting. A minimum can't: once it's deleted you need the next one. So each
group keeps its values sorted (`SortedBag`). `ORDER BY ... LIMIT` has the same problem and keeps all
of its rows sorted.

## Sums that don't drift

With floats, adding x and then subtracting it doesn't always get you back where you started. In a
sum that is updated forever, those errors stay. Decimals are stored as whole numbers (paise, not
rupees), which fixes it for them. A double is always a whole number times a power of two no smaller
than 2^-1074, so doubles are scaled up by 2^1074 and added as Python integers. After 200,000 random
inserts and deletes the error is zero. A plain float total was off by 0.0000029.

## Recursion

Take the edges A->B, B->C and C->B, and ask what A can reach. Now delete A->B.

B was reached twice, from A and from C. C was reached once, from B. After the delete, both still have
one way of being reached, so a simple count keeps them.

Instead, each row keeps the round in which it was reached. B is reached in round 0, from A. C is
reached in round 1, from B. B is reached again in round 2, from C. Take away round 0 and C loses its
reason in round 1, which takes away B's reason in round 2. Nothing is left.

Two details in `recursion.py`:

- When a row from round i joins a row from round j, the result belongs to round max(i, j), since it
  needs both. That can be a round the loop hasn't got to yet, so results wait in a queue.
- `TimedDistinct` keeps the history of each row, such as `{0: +1, 2: +1}`. When the history changes,
  it works out when the row was present before and after, and passes on the difference.

The other well-known method, DRed, deletes everything that might be affected and then puts back what
still has a reason to be there. It's simpler, but in a well-connected network it can throw away
almost everything for one deleted edge.

## Getting rid of subqueries

The operators only know joins, grouping and so on, so the planner rewrites subqueries into those.

- `EXISTS` becomes a join with the distinct matching keys.
- `NOT EXISTS` is all the rows minus the ones that match. An outer join is the inner join plus those
  leftover rows padded with NULLs.
- `(SELECT AVG(x) ... WHERE inner.k = outer.k)` becomes a GROUP BY on k, joined back.

Two traps. A `COUNT` rewritten this way gives NULL where there are no matches, when it should give 0,
so the planner fills in the missing value. And `x NOT IN (...)` is never true if the list contains a
NULL, so the planner tracks whether there is one.

## Generated code

Each operator writes the source of its inner loop with the query's expressions already in it, and
compiles that once. Walking a tree of expression objects for every row would be much slower. NumPy
would be faster for big changes, but its fixed cost per call is too high when ten rows change.

## Checking it

When the engine and DuckDB disagree, the engine isn't always wrong. During development there were
three kinds of disagreement:

1. `NOT LIKE` treated as `LIKE`. A real bug. The parser marks it with a flag that was being ignored.
2. A recursive query that joins the result with itself. DuckDB only joins the newest rows with each
   other, which misses some results. The test now gives DuckDB an equivalent query without that.
3. 15.125 against 15.13. DuckDB rounds when a decimal type would need more than 38 digits.

The benchmark had problems too. Three TPC-H queries don't read the tables that were being changed, so
they looked infinitely fast; they now get changes to a table they do read. And new orders were first
made by copying current ones, so after enough rounds the same few orders were everywhere. They're now
copied from the original data.

## What I'd do next

Let views share a hash table when they join the same table on the same column. That's where most of
the memory goes. After that, a transaction log and snapshots, so it survives a restart.

## Reading

- [DBSP](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf), Budiu and others, 2023
- [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf), McSherry and
  others, 2013
- [Maintaining Views Incrementally](https://doi.org/10.1145/170035.170066), Gupta and others, 1993.
  Counting and DRed.
- [Unnesting Arbitrary Queries](https://dl.gi.de/handle/20.500.12116/2418), Neumann and Kemper, 2015
