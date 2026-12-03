"""
The mutation/ownership model on the stores it admits, oracle-verified against CPython: the blessed allocation
idioms, stores joined under residual branches, the borrow overlay of an active loop, and fresh comprehension elements.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from jaxtyping import Float64

from holoso import UnsupportedConstruct
from holoso._eel import lower

from ._eeloracle import assert_hir_matches_reference
from ._modelref import DEFAULT_UNROLL_MAX_TRIPS

type _Row = Mapping[str, float | bool | int]


def _oracle(fn: Callable[..., object], vectors: Sequence[_Row]) -> None:
    compared = assert_hir_matches_reference(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, fn, vectors, label=fn.__name__)
    assert compared == len(vectors)


# ---------------------------------------------------------------------- blessed idioms, oracle-verified


def _zeros_seed(x: float) -> tuple[float, float, float]:
    acc = np.zeros(3)
    acc[0] = x
    acc[1] = acc[0] + 1.0
    acc[2] += 2.5
    return acc[0], acc[1], acc[2]


def _int_accumulator(n: int) -> tuple[int, int]:
    hist = np.array([0, 10])
    hist[0] = n
    hist[1] += n
    return hist[0], hist[1]


def _multi_axis_accumulate(x: float) -> float:
    m = np.zeros((2, 2))
    m[0, 0] = x
    m[1, 1] = m[0, 0] + 1.0
    m[0][1] = 3.0
    return m[1, 1] + m[0, 1]  # type: ignore[no-any-return]


_COLUMN = 1


def _store_reading_its_own_element(n: int, x: float) -> float:
    m = np.zeros((2, 2))
    t = (np.array([x, 0.0]), 2.0)
    for _ in range(n):
        m[0][1] = m[0][1] + x
        m[1][0] = m[0][_COLUMN] - x
        t[0][1] = t[0][1] + t[1]
    m[1][1] = m[0][-1] + m[0:1][0, 1] + m[0][0:2][1]
    return m[0][1] + m[1][0] + m[1][1] + t[0][1]  # type: ignore[no-any-return]


def test_a_store_reads_its_own_element_through_the_same_path() -> None:
    # The row `m[0]` read on the way to `m[0][1]` is held by no handle, so it does not block the store after it.
    _oracle(_store_reading_its_own_element, [{"n": 0, "x": 1.5}, {"n": 3, "x": -0.25}])


def _delay_line(x: float) -> tuple[float, float]:
    line = np.array([1.0, 2.0])
    line = np.array((*line[1:], x))
    return line[0], line[1]


def _whole_array_accumulate(x: float) -> float:
    acc = np.zeros(2)
    acc += np.array([x, x])
    acc *= 2.0
    acc /= 4.0
    acc -= 0.5
    return acc[1]  # type: ignore[no-any-return]


def _array_copy_is_writable(x: float) -> float:
    a = np.array([x, 2.0])
    b = np.array(a)
    b[0] = 9.0
    return a[0] + b[0]  # type: ignore[no-any-return]


def _len_is_not_a_handle(x: float) -> float:
    a = np.zeros(2)
    n = len(a)
    a[0] = float(n) + x
    return a[0]  # type: ignore[no-any-return]


def _fresh_argument_is_mutable(x: float) -> float:
    return _bump(np.array([x, 0.0]))


def _bump(v: Float64[np.ndarray, "2"]) -> float:
    v[0] += 1.0
    return v[0]  # type: ignore[no-any-return]


def _tuple_mid_path(x: float) -> float:
    c = (np.zeros(1), np.zeros(1))
    c[0][0] = x
    return c[0][0]  # type: ignore[no-any-return]


def _int_leaf_promotes_into_float_array(n: int) -> float:
    m = np.zeros(2)
    m[0] = n
    return m[0]  # type: ignore[no-any-return]


def test_blessed_idioms_admit_and_match_the_host() -> None:
    for fn in (
        _zeros_seed,
        _multi_axis_accumulate,
        _delay_line,
        _whole_array_accumulate,
        _array_copy_is_writable,
        _len_is_not_a_handle,
        _fresh_argument_is_mutable,
        _tuple_mid_path,
    ):
        _oracle(fn, [{"x": 2.0}, {"x": -0.5}])
    _oracle(_int_accumulator, [{"n": 3}, {"n": -7}])
    _oracle(_int_leaf_promotes_into_float_array, [{"n": 5}])


def _augmented_element_via_the_chained_spelling(v: float) -> float:
    m = np.zeros((2, 2))
    m[0][0] += v
    return m[0][0]  # type: ignore[no-any-return]


def test_augmented_element_stores_stay_admitted() -> None:
    _oracle(_augmented_element_via_the_chained_spelling, [{"v": 2.0}])


# ---------------------------------------------------------------------- aliasing, observed through the other handle
# Each kernel stores through one handle and reads through another, so CPython's answer shows the aliasing. The compiler
# may refuse any of them, but must never build one that answers otherwise.


def _alias_by_name(x: float) -> float:
    a = np.zeros(2)
    b = a
    b[0] = x
    return a[0]  # type: ignore[no-any-return]


def _alias_multi_target(x: float) -> float:
    a = b = np.zeros(1)
    a[0] = x
    return b[0]  # type: ignore[no-any-return]


def _alias_walrus_embedding(x: float) -> float:
    z = ((t := np.zeros(1)), 2.0)
    t[0] = x
    return z[0][0] + z[1]  # type: ignore[no-any-return]


def _alias_by_unpacking(x: float) -> float:
    pair = (np.zeros(1), np.zeros(1))
    r, _ = pair
    r[0] = x
    return pair[0][0]  # type: ignore[no-any-return]


def _alias_by_extraction(x: float) -> float:
    s = [np.zeros(2), np.zeros(2)]
    v = s[0]
    s[0][1] = x
    return v[1]  # type: ignore[no-any-return]


def _alias_by_a_row_view(x: float) -> float:
    m = np.zeros((2, 2))
    row = m[0, :]
    m[0, 1] = x
    return row[1]  # type: ignore[no-any-return]


def _alias_by_embedding(x: float) -> float:
    row = np.zeros(1)
    c = (row, 2.0)
    row[0] = x
    return c[0][0]  # type: ignore[no-any-return]


def _alias_through_a_sequence_slice(x: float) -> float:
    nested = (np.zeros(1), np.zeros(1))
    view = nested[0:1]
    nested[0][0] = x
    return view[0][0]  # type: ignore[no-any-return]


def _alias_by_asarray(x: float) -> float:
    a = np.array([0.0, 2.0])
    b = np.asarray(a)
    a[0] = x
    return b[0]  # type: ignore[no-any-return]


def _alias_by_transpose(x: float) -> float:
    v = np.array([0.0, 2.0])
    w = v.T
    v[0] = x
    return w[0]  # type: ignore[no-any-return]


def _alias_by_a_tensor_slice(x: float) -> float:
    v = np.array([0.0, 2.0, 3.0])
    head = v[0:2]
    v[0] = x
    return head[0]  # type: ignore[no-any-return]


def _alias_by_a_callee(x: float) -> float:
    a = np.array([x, 0.0])
    r = _bump(a)
    return r + a[0]  # type: ignore[no-any-return]


def _alias_while_iterating(x: float) -> float:
    v = np.array([x, 1.0])
    total = 0.0
    for item in v:
        v += 1.0
        total = total + item
    return total


def _alias_by_a_join(c: bool, x: float) -> float:
    a = np.array([x])
    b = np.array([2.0])
    xs = a if c else b
    xs[0] = 5.0
    return a[0] + b[0]  # type: ignore[no-any-return]


@dataclass(frozen=True)
class _Holder:
    v: Float64[np.ndarray, "2"]


def _alias_by_a_record_field(x: float) -> float:
    r = _Holder(np.array([x, 2.0]))
    v = r.v
    v[0] = 5.0
    return r.v[0]  # type: ignore[no-any-return]


def _alias_by_a_bound_method(x: float) -> float:
    v = np.array([x, 2.0])
    raveled = v.ravel
    v[0] = 5.0
    return raveled()[0]  # type: ignore[no-any-return]


def _alias_by_an_iterator(x: float) -> float:
    v = np.array([x, 2.0])
    pairs = enumerate(v)
    v[0] = 5.0
    total = 0.0
    for _, item in pairs:
        total = total + item
    return total


def _alias_by_a_comprehension(x: float) -> float:
    v = np.array([x, 2.0])
    rows = [v for _ in range(2)]
    v[0] = 5.0
    return rows[0][0]  # type: ignore[no-any-return]


_CAPTURED = np.array([7.0, 2.0])


def _alias_by_a_capture(x: float) -> float:
    v = _CAPTURED
    previous = v[0]
    v[0] = x
    return previous  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    "kernel",
    [
        _alias_by_name,
        _alias_multi_target,
        _alias_walrus_embedding,
        _alias_by_unpacking,
        _alias_by_extraction,
        _alias_by_a_row_view,
        _alias_by_embedding,
        _alias_through_a_sequence_slice,
        _alias_by_asarray,
        _alias_by_transpose,
        _alias_by_a_tensor_slice,
        _alias_by_a_callee,
        _alias_while_iterating,
        _alias_by_a_record_field,
        _alias_by_a_bound_method,
        _alias_by_an_iterator,
        _alias_by_a_comprehension,
        _alias_by_a_capture,
    ],
    ids=lambda kernel: kernel.__name__,
)
def test_an_aliased_store_never_answers_otherwise_than_the_host(kernel: Callable[[float], float]) -> None:
    try:
        lower(kernel, DEFAULT_UNROLL_MAX_TRIPS)
    except UnsupportedConstruct:
        return
    _oracle(kernel, [{"x": 1.5}, {"x": -0.25}])


def test_a_store_through_a_join_never_answers_otherwise_than_the_host() -> None:
    try:
        lower(_alias_by_a_join, DEFAULT_UNROLL_MAX_TRIPS)
    except UnsupportedConstruct:
        return
    _oracle(_alias_by_a_join, [{"c": True, "x": 1.5}, {"c": False, "x": 1.5}])


# ---------------------------------------------------------------------- store admission under residual branches


def _store_under_a_residual_branch(c: bool, x: float) -> float:
    acc = np.zeros(2)
    if c:
        acc[0] = x
    else:
        acc[0] = -x
    acc[1] = acc[0] * 2.0
    return acc[0] + acc[1]  # type: ignore[no-any-return]


def test_stores_join_leafwise_under_residual_branches() -> None:
    _oracle(_store_under_a_residual_branch, [{"c": True, "x": 2.0}, {"c": False, "x": 2.0}])


# ---------------------------------------------------------------------- the borrow overlay


def _borrow_lifts_at_loop_end(x: float) -> float:
    v = np.array([x, 2.0])
    acc = 0.0
    for a in v:
        acc = acc + a
    v[0] = acc
    return v[0] + v[1]  # type: ignore[no-any-return]


def _loop_indexed_accumulate(x: float) -> float:
    acc = np.zeros(2)
    for i in range(2):
        acc[i] += x * float(i + 1)
    return acc[0] + acc[1]  # type: ignore[no-any-return]


def test_the_borrow_is_scoped_to_the_loop() -> None:
    for fn in (_borrow_lifts_at_loop_end, _loop_indexed_accumulate):
        _oracle(fn, [{"x": 2.0}, {"x": -0.5}])


# ---------------------------------------------------------------------- comprehension embedding


def _comp_elements_stay_fresh(x: float) -> float:
    rows = [np.array((x, 1.0)) for _ in (0, 1)]
    rows[0][0] = x + 2.0
    return rows[0][0] + rows[1][0]  # type: ignore[no-any-return]


def test_fresh_per_iteration_elements_stay_writable() -> None:
    _oracle(_comp_elements_stay_fresh, [{"x": 2.0}, {"x": -0.5}])
