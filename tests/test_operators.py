"""The delta contract of each operator, checked with random Z-sets."""

from hypothesis import given
from hypothesis import strategies as st

from ivm import plan as p
from ivm import types as ty
from ivm.circuit import Circuit
from ivm.expr import compare, lit
from ivm.operators import SortedBag
from ivm.zset import add_into, difference, from_rows, negate, to_rows

COLUMNS = ((ty.INT, True), (ty.INT, False))
SCAN = p.Scan("t", (0, 1), COLUMNS)
OTHER = p.Scan("u", (0, 1), COLUMNS)
A, B = SCAN.cols()

rows = st.lists(st.tuples(st.none() | st.integers(0, 3), st.integers(0, 3)), max_size=8)
versions = st.lists(st.tuples(rows, rows), min_size=1, max_size=5)

PLANS = {
    "filter": p.Map(SCAN, (compare("gt", B, lit(1, ty.INT)),), (B,)),
    "join": p.Join(SCAN, OTHER, (A,), (A,), (), (A, B, p.col(3, ty.INT, False))),
    "null_safe_join": p.Join(SCAN, OTHER, (A,), (A,), (), (A, B), True),
    "distinct": p.Distinct(p.Map(SCAN, (), (A,))),
    "minus": p.Combine((SCAN, SCAN, OTHER), (1, 1, -1)),
    "aggregate": p.Aggregate(
        SCAN,
        (B,),
        (p.Agg("count"), p.Agg("sum", A), p.Agg("min", A), p.Agg("max", A),
         p.Agg("avg", A), p.Agg("count", A, True)),
    ),
    "global": p.Aggregate(SCAN, (), (p.Agg("count", A), p.Agg("max", A))),
    "topk": p.TopK(SCAN, ((1, True, False),), 3, 1),
}  # fmt: skip


@given(st.sampled_from(sorted(PLANS)), versions)
def test_sum_of_deltas_equals_batch_result(name, history):
    """After any sequence of table versions, the accumulated output is Q(tables)."""
    plan = PLANS[name]
    circuit = Circuit()
    t, u = ({}, {})
    out = dict(circuit.add(plan, {"t": t, "u": u}))
    for t_rows, u_rows in history:
        nt, nu = from_rows(t_rows), from_rows(u_rows)
        change = {"t": difference(nt, t), "u": difference(nu, u)}
        add_into(out, circuit.step(change).get(plan, {}))
        t, u = nt, nu
        assert out == Circuit().add(plan, {"t": t, "u": u})
    back = {"t": negate(t), "u": negate(u)}
    circuit.step(back)
    assert circuit.state_rows() == (1 if name == "global" else 0)


@given(rows, rows)
def test_zset_group_laws(a, b):
    x, y = from_rows(a), from_rows(b)
    assert add_into(dict(x), difference(y, x)) == y
    assert add_into(dict(x), negate(x)) == {}
    assert sorted(map(str, to_rows(x))) == sorted(map(str, a))


@given(st.lists(st.integers(0, 6), max_size=30))
def test_sorted_bag_matches_a_list(values):
    bag, plain = SortedBag(), []
    for i, v in enumerate(values):
        if i % 3 == 2 and plain:
            gone = plain.pop(v % len(plain))
            bag.add(gone, -1)
        else:
            plain.append(v)
            bag.add(v, 1)
        assert (bag.min(), bag.max()) == (min(plain, default=None), max(plain, default=None))
