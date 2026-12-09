"""
Loops and comprehensions: static unrolling (trip-by-trip, budget-bounded), the residual while with its
loop-carried scalar phis (a local aggregate rides them leaf by leaf) and break/continue exit lanes, and the counted
for. The shapes are oracle-verified against CPython or pinned on the public artifacts.
"""

from collections.abc import Callable, Mapping, Sequence

import dataclasses
import itertools
import tracemalloc

import numpy as np
import pytest
from jaxtyping import Float64

import holoso
from holoso import OperatorOptions, Options
from holoso._eel import lower

from ._eeloracle import assert_hir_matches_reference
from ._modelref import DEFAULT_UNROLL_MAX_TRIPS, default_options
from ._public import strip_locations
from . import _options as lean

type _Row = Mapping[str, float | bool | int]

_MIN_OPTIONS = Options(operator=OperatorOptions(), wmultiplier=18)


def _oracle(fn: Callable[..., object], vectors: Sequence[_Row]) -> None:
    compared = assert_hir_matches_reference(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, fn, vectors, label=fn.__name__)
    assert compared == len(vectors)


def _as_int(value: object) -> int:
    assert isinstance(value, holoso.IntValue)
    return int(value)


_X_ROWS: list[_Row] = [{"x": 2.0}, {"x": -1.5}, {"x": 0.0}, {"x": 7.25}]


# ---------------------------------------------------------------------- static unrolling


def _range_sum(x: float) -> float:
    acc = x
    for i in range(4):
        acc = acc + float(i)
    return acc


def _range_bounds(x: float) -> float:
    acc = x
    for i in range(1, 4):
        acc = acc * float(i)
    return acc


def _range_step(x: float) -> float:
    acc = x
    for i in range(5, 1, -2):
        acc = acc + float(i)
    return acc


def _sequence_iteration(x: float) -> float:
    acc = 0.0
    for w in (0.5, 0.25, x):
        acc = acc + w
    return acc


def _tuple_target(x: float) -> float:
    acc = 0.0
    for a, b in ((x, 2.0), (3.0, x), (0.5, 0.25)):
        acc = acc + a * b
    return acc


def _enumerated_sequence(x: float) -> float:
    acc = 0.0
    for k, w in enumerate((0.5, 0.25, x)):
        acc = acc + float(k) * w
    return acc


def _enumerated_with_start(x: float) -> float:
    acc = 0.0
    for k, w in enumerate((x, 2.0 * x), 1):
        acc = acc + float(k) * w
    for k, w in enumerate((x, -x), start=2):
        acc = acc + float(k) * w
    return acc


def _enumerated_range(x: float) -> float:
    acc = x
    for k, n in enumerate(range(2, 5)):
        acc = acc + float(k * n)
    return acc


def _enumerated_pairs_unspread(x: float) -> float:
    acc = 0.0
    for p in enumerate((x, 2.0)):
        acc = acc + p[1] + float(p[0])
    return acc


def _materialized_enumerate(x: float) -> float:
    pairs = tuple(enumerate((x, 2.0)))
    return pairs[0][1] + pairs[1][1] + float(pairs[1][0])


def _enumerate_inside_residual_while(x: float) -> float:
    while x < 8.0:
        acc = 0.0
        for k, w in enumerate((0.5, 0.25)):
            acc = acc + float(k) * w
        x = x + 1.0 + acc
    return x


def _stale_tuple_target(flag: bool) -> int:
    acc = 0
    for step in range(2):
        items = ((True, 1),) if step == 0 else ((2, 2),)
        take = True if step == 0 else flag
        if take:
            for ignored, value in items:
                acc = acc + value
            ignored = 0
    return acc


def test_a_tuple_target_s_hidden_binding_ends_with_its_loop() -> None:
    """A later join must not meet the item the hidden binding last held, whose leaves need not agree in type."""
    _oracle(_stale_tuple_target, [{"flag": False}, {"flag": True}])


def _heterogeneous_items_behind_a_break(x: float, flag: bool) -> float:
    acc = 0.0
    for item in ((True, 1), (2, 2)):
        item = 0  # type: ignore[assignment]
        if flag:
            break
        acc = acc + x
    return acc


def _heterogeneous_tuple_targets_behind_a_break(x: float, flag: bool) -> float:
    acc = 0.0
    for a, b in ((True, 1), (2, 2)):
        a = 0
        b = 0
        if flag:
            break
        acc = acc + x
    return acc


def test_a_loop_s_lanes_meet_without_the_temps_of_earlier_trips() -> None:
    rows: list[_Row] = [{"x": 1.5, "flag": False}, {"x": 1.5, "flag": True}]
    _oracle(_heterogeneous_items_behind_a_break, rows)
    _oracle(_heterogeneous_tuple_targets_behind_a_break, rows)


def _stale_trip_temp(flag: bool) -> int:
    acc = 0
    for step in range(2):
        take = True if step == 0 else flag
        if take:
            pair = (True, 1) if step == 0 else (2, 2)
            acc = acc + pair[1]
            pair = (0, 0)
    return acc


def test_a_later_trip_s_join_meets_no_temp_of_an_earlier_trip() -> None:
    _oracle(_stale_trip_temp, [{"flag": False}, {"flag": True}])


def _comprehension_trip_temp(flag: bool) -> int:
    values = [(pair[1][0] if pair[0] else 0) for pair in ((True, (True,)), (flag, (2,)))]
    return values[1]


def _comprehension_target_past_its_scope(flag: bool) -> int:
    acc = 0
    for step in range(2):
        items = (True,) if step == 0 else (2,)
        take = True if step == 0 else flag
        if take:
            acc = acc + len([item for item in items])
    return acc


def test_a_comprehension_s_bindings_end_with_each_trip() -> None:
    rows: list[_Row] = [{"flag": False}, {"flag": True}]
    _oracle(_comprehension_trip_temp, rows)
    _oracle(_comprehension_target_past_its_scope, rows)


def _vector_iteration(x: float) -> float:
    acc = 0.0
    for v in np.array([x, 2.0, 3.0]):
        acc = acc + v
    return acc


def _matrix_row_iteration(x: float) -> float:
    acc = 0.0
    for row in np.array([[x, 1.0], [2.0, 3.0]]):
        acc = acc + row[0] * row[1]
    return acc


def _nested_static(x: float) -> float:
    acc = x
    for i in range(2):
        for j in range(3):
            acc = acc + float(i * 3 + j)
    return acc


def _target_survives(x: float) -> float:
    for w in (1.0, 2.0, x):
        pass
    return w


def _return_inside_static_loop(x: float) -> float:
    for w in (1.0, 2.0, 3.0):
        if w > 1.5:
            return x * w
        x = x + w
    return x


def _static_while(x: float) -> float:
    k = 3
    while k > 0:
        x = x * 2.0
        k = k - 1
    return x


def _static_while_walrus(x: float) -> float:
    k = 6
    while (half := k // 2) > 0:
        x = x + float(half)
        k = k - 2
    return x + float(half)


def _range_len_and_rebuild(x: float) -> float:
    span = range(3)
    ns = list(range(1, 3))
    return x * float(len(span)) + float(ns[0] + ns[1])


def _empty_range(x: float) -> float:
    acc = x
    for i in range(0):
        acc = acc + float(i)
    return acc


def test_static_loops_unroll_and_match_cpython() -> None:
    for fn in (
        _range_sum,
        _range_bounds,
        _range_step,
        _sequence_iteration,
        _tuple_target,
        _enumerated_sequence,
        _enumerated_with_start,
        _enumerated_range,
        _enumerated_pairs_unspread,
        _materialized_enumerate,
        _enumerate_inside_residual_while,
        _vector_iteration,
        _matrix_row_iteration,
        _nested_static,
        _target_survives,
        _return_inside_static_loop,
        _static_while,
        _static_while_walrus,
        _range_len_and_rebuild,
        _empty_range,
    ):
        _oracle(fn, _X_ROWS)


# ---------------------------------------------------------------------- the residual while


def _countdown(x: float) -> float:
    while x > 0.0:
        x = x - 1.0
    return x


def _int_entry_promotes(x: float) -> float:
    scale = 1
    while x > 1.0:
        scale = scale / 2.0  # type: ignore[assignment]
        x = x - 1.0
    return float(scale)


def _float_entry_int_back(x: float) -> float:
    y = 1.5
    while x > 0.0:
        y = 1
        x = x - 1.0
    return y


def _header_walrus_zero_trip(x: float) -> float:
    while (last := x) > 0.0:
        x = x - 1.0
    return last


def _header_walrus_rebinds_a_carry(q: float) -> float:
    j = 50.0
    while (j := q * 2.0) < 10.0:
        q = q + 1.0
    return j + q


def _bool_carry(x: float) -> bool:
    odd = False
    while x > 0.0:
        odd = not odd
        x = x - 1.0
    return odd


def _nested_residual(x: float) -> float:
    total = 0.0
    while x > 0.0:
        y = x
        while y > 1.0:
            y = y * 0.5
            total = total + 1.0
        x = x - 2.0
    return total


def _static_inside_residual(x: float) -> float:
    while x > 1.0:
        for _ in (0, 1):
            x = x * 0.5
    return x


def _residual_inside_static(x: float) -> float:
    for k in (1.0, 2.0):
        while x > k:
            x = x - k
    return x


def _residual_inside_branch(x: float, up: bool) -> float:
    if up:
        while x < 10.0:
            x = x * 2.0 + 1.0
    return x


def _int_carry(x: float) -> int:
    count = 0
    while x > 0.0:
        count = count + 1
        x = x - 1.0
    return count


def _residual_int_back(x: float, n: int) -> float:
    y = 0.5
    while x > 0.0:
        y = n + n
        x = x - 1.0
    return y


def test_residual_whiles_match_cpython() -> None:
    _oracle(_countdown, [{"x": 3.5}, {"x": 0.0}, {"x": -2.0}, {"x": 0.25}])
    _oracle(_int_entry_promotes, [{"x": 3.0}, {"x": 0.5}])
    _oracle(_float_entry_int_back, [{"x": 2.0}, {"x": -1.0}])
    _oracle(_header_walrus_zero_trip, [{"x": 2.5}, {"x": 0.0}, {"x": -3.0}])
    _oracle(_header_walrus_rebinds_a_carry, [{"q": 1.0}, {"q": 6.0}])
    _oracle(_bool_carry, [{"x": 3.0}, {"x": 4.0}, {"x": 0.0}])
    _oracle(_nested_residual, [{"x": 7.0}, {"x": 0.5}, {"x": -1.0}])
    _oracle(_static_inside_residual, [{"x": 9.0}, {"x": 1.0}])
    _oracle(_residual_inside_static, [{"x": 8.5}, {"x": 0.75}])
    _oracle(_residual_inside_branch, [{"x": 1.0, "up": True}, {"x": 1.0, "up": False}, {"x": 12.0, "up": True}])
    _oracle(_int_carry, [{"x": 3.5}, {"x": 0.0}, {"x": 1.0}])
    _oracle(_residual_int_back, [{"x": 2.0, "n": 3}, {"x": 0.0, "n": 3}, {"x": 1.0, "n": -4}])


def test_the_public_artifacts_discriminate_unrolling_from_residualization() -> None:
    """
    The unroll-vs-residualize decision is itself public: a residual while keeps loop-carried phis in the
    location-stripped `frontend_ir[-1]` and makes the transaction latency data-dependent (max latency `None`),
    while an unrolled loop leaves neither.
    """
    unrolled = holoso.synthesize(
        _static_while, Options(operator=OperatorOptions(fmul_ilog2=lean.fmul_ilog2()), wmultiplier=18), name="k"
    )
    residual = holoso.synthesize(
        _countdown, Options(operator=OperatorOptions(fadd=lean.fadd(), fcmp=lean.fcmp()), wmultiplier=18), name="k"
    )
    assert unrolled.latency[1] is not None
    assert residual.latency[1] is None
    unrolled_lines = strip_locations(unrolled.frontend_ir[-1]).splitlines()
    residual_lines = strip_locations(residual.frontend_ir[-1]).splitlines()
    assert not any(line.lstrip().startswith("phi %") for line in unrolled_lines)
    assert any(line.lstrip().startswith("phi %") for line in residual_lines)


def _array_store_inside_residual(x: float) -> float:
    v = np.zeros(2)
    while x > 0.0:
        v[0] = x
        x = x - 1.0
    return v[0]  # type: ignore[no-any-return]


# ---------------------------------------------------------------------- local aggregates across the back edge


_XN: list[_Row] = [{"x": x, "n": n} for n in (0, 1, 2, 5) for x in (1.5, -0.75)]


def _carried_array_stores(x: float, n: int) -> float:
    a = np.array([x, 0.0])
    c = np.array([0, 1])
    i = 0
    while i < n:
        a[1] += a[0]
        a[0] = a[0] * 0.5
        c[0] = c[0] + c[1]
        i += 1
    return a[0] + a[1] + float(c[0])  # type: ignore[no-any-return]


def _carried_array_through_exit_lanes(x: float, n: int) -> float:
    a = np.zeros(3)
    for i in range(n):
        a[0] += x
        if a[0] > 2.5:
            a[2] = 1.0
            break
        if x < 0.0:
            continue
        a[1] += 1.0
    return a[0] + 10.0 * a[1] + 100.0 * a[2]  # type: ignore[no-any-return]


def _carried_sequence_spine_and_whole_array_update(x: float, n: int) -> float:
    rows = [np.zeros(2), np.array([1.0, 2.0])]
    whole = np.array([x, 1.0])
    for i in range(n):
        rows[0][1] += x
        rows[1][0] *= 1.5
        whole += float(i)
    return rows[0][1] + rows[1][0] + whole[0] + whole[1]  # type: ignore[no-any-return]


def _carried_under_nested_loops_and_branches(x: float, n: int) -> float:
    a = np.zeros(2)
    i = 0
    while i < n:
        j = 0
        while j < i:
            if x > float(j):
                a[0] += x
            else:
                a[1] -= 1.0
            j += 1
        a[1] += a[0]
        i += 1
    return a[0] + 3.0 * a[1]  # type: ignore[no-any-return]


def _store_then_alias_in_the_same_trip(x: float, n: int) -> float:
    # The store is judged while the array is unique; the alias made later in the trip dies before the next store.
    a = np.zeros(2)
    acc = 0.0
    for i in range(n):
        a[0] += x
        held = a
        acc += held[0]
    return acc + a[0]  # type: ignore[no-any-return]


def _store_then_rebind_to_a_view(x: float, n: int) -> Float64[np.ndarray, "2 2"]:
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    for i in range(n):
        a[0, 1] += x * float(i + 1)
        a = a.T
    return a


def _views_of_one_base_rebound(x: float, n: int) -> float:
    m = np.array([[1.0, x], [3.0, 4.0]])
    v = m[0]
    acc = 0.0
    for i in range(n):
        acc += v[1]
        if x > float(i):
            v = m[1]
        else:
            v = m[0]
    return acc + v[0]  # type: ignore[no-any-return]


def _fresh_rebind_on_a_break_lane(x: float, n: int) -> float:
    a = np.zeros(2)
    for i in range(n):
        if x > 1.0:
            a = np.array([7.0, 8.0])
            break
        a[0] += x
    return a[0] + 10.0 * a[1]  # type: ignore[no-any-return]


def _accumulate(x: float, n: int) -> Float64[np.ndarray, "2"]:
    a = np.zeros(2)
    for i in range(n):
        a[0] += x
        if a[0] > 2.5:
            return a
        a[1] += 1.0
    return a


def _callee_return_crossing_its_loop(x: float, n: int) -> float:
    got = _accumulate(x, n)
    other = _accumulate(2.0 * x, n)
    return got[0] + 10.0 * got[1] + 100.0 * other[0] + 1000.0 * other[1]  # type: ignore[no-any-return]


def _root_return_inside_the_loop(x: float, n: int) -> Float64[np.ndarray, "2"]:
    a = np.zeros(2)
    for i in range(n):
        a[0] += x
        if a[0] > 2.5:
            return np.array(a)
        a[1] += 1.0
    return np.array(a)


def _keeps(t: tuple[float, Float64[np.ndarray, "2"]]) -> tuple[float, Float64[np.ndarray, "2"]]:
    return t


def _int_leaf_promotes_beside_an_array(x: float, n: int) -> float:
    s = (1, np.zeros(2))
    for i in range(n):
        s = _keeps(s)  # type: ignore[assignment]
    return s[1][0] + s[0] + x  # type: ignore[no-any-return]


def test_local_aggregates_are_carried_leafwise_across_a_residual_loop() -> None:
    _oracle(_array_store_inside_residual, _X_ROWS)
    for fn in [
        _carried_array_stores,
        _carried_array_through_exit_lanes,
        _carried_sequence_spine_and_whole_array_update,
        _carried_under_nested_loops_and_branches,
        _store_then_alias_in_the_same_trip,
        _store_then_rebind_to_a_view,
        _views_of_one_base_rebound,
        _fresh_rebind_on_a_break_lane,
        _callee_return_crossing_its_loop,
        _root_return_inside_the_loop,
    ]:
        _oracle(fn, _XN)


def test_an_int_leaf_of_a_carried_sequence_promotes_like_a_scalar_carry() -> None:
    _oracle(_int_leaf_promotes_beside_an_array, _XN)


class _SeedsFromStateAndInstalls:
    def __init__(self) -> None:
        self.w = np.array([1.0, 0.0])

    def step(self, x: float, n: int) -> float:
        a = np.array(self.w)
        for i in range(n):
            a[0] = a[0] * 0.5 + x
            if a[0] > 3.0:
                break
            a[1] += a[0]
        self.w = a
        return a[1]  # type: ignore[no-any-return]


def test_a_carried_local_array_installs_into_state_after_the_loop() -> None:
    _oracle(_SeedsFromStateAndInstalls().step, [{"x": 1.5, "n": 2}, {"x": -0.75, "n": 0}, {"x": 4.0, "n": 3}])


def _break_under_residual_condition(x: float) -> float:
    for i in range(3):
        if x > float(i):
            break
        x = x + 1.0
    return x


# ---------------------------------------------------------------------- loop-internal break and continue


def _continue_in_residual_while(x: float) -> float:
    while x > 0.0:
        if x > 4.0:
            x = x - 4.0
            continue
        x = x - 1.0
    return x


def _break_static(x: float) -> float:
    acc = x
    for i in range(5):
        if i == 3:
            break
        acc = acc + float(i)
    return acc


def _continue_static(x: float) -> float:
    acc = x
    for i in range(5):
        if i == 2:
            continue
        acc = acc + float(i)
    return acc


def _break_at_threshold(t: float) -> float:
    acc = 0.0
    for i in range(4):
        if float(i) >= t:
            break
        acc = acc * 2.0 + float(i) + 1.0
    return acc


def _continue_under_residual_condition(x: float) -> float:
    acc = 0.0
    for i in range(4):
        if x > float(i):
            continue
        acc = acc + x + float(i)
    return acc


def _break_then_continue(x: float) -> float:
    acc = 0.0
    for i in range(4):
        if acc > x:
            break
        if float(i) == 2.0:
            continue
        acc = acc + float(i) + 1.0
    return acc


def _unrolled_break_inside_residual_while(x: float, n: float) -> float:
    while n > 0.0:
        for i in range(4):
            if x > float(i):
                break
            x = x + 0.5
        n = n - 1.0
    return x


def _continue_then_break(x: float) -> float:
    marker = -1.0
    for i in range(3):
        if x > float(i):
            continue
        marker = float(i) * 10.0 + 1.0
        break
    return marker


def _continue_then_break_while(x: float) -> float:
    marker = -1.0
    k = 0
    while k < 3:
        k = k + 1
        if x > float(k):
            continue
        marker = float(k) * 10.0 + 1.0
        break
    return marker


def _return_and_break_helper(x: float, y: float) -> float:
    for _ in range(1):
        if x > 0.0:
            return x
        if y > 1.0:
            break
    while y > 0.0:
        y = y - 1.0
    return y


def _residual_while_behind_a_return(x: float, y: float) -> float:
    return _return_and_break_helper(x, y)


def _early_convergence(x: float, tol: float) -> float:
    err = x
    steps = 0.0
    while err > tol:
        err = err * 0.5
        steps = steps + 1.0
        if steps > 6.0:
            break
    return err + steps * 0.001


def _int_rebind_on_continue(c: bool, x: float) -> float:
    y = 0.0
    while x > 0.0:
        x = x - 1.0
        if c:
            y = 1
            continue
        y = 2
    return y


def _continue_only_body(x: float) -> float:
    while x > 0.0:
        x = x - 1.5
        continue
    return x


def _skim_then_break(x: float, n: float) -> float:
    hits = 0.0
    while n > 0.0:
        n = n - 1.0
        if x > n:
            hits = hits + 1.0
            continue
        break
    return hits + n * 0.5


def _mixed_exits(x: float, lim: float) -> float:
    acc = 0.0
    while x > 0.0:
        x = x - 1.0
        if acc > lim:
            return acc * 2.0
        if x > 3.0:
            acc = acc + 2.0
            continue
        if x < 0.5:
            break
        acc = acc + 1.0
    return acc + x


def _flag_on_break(x: float) -> float:
    found = False
    while x > 0.0:
        x = x - 1.0
        if x < 1.0:
            found = True
            break
    return x + (2.0 if found else 0.5)


def _two_breaks(x: float, a: float) -> float:
    tag = 0.0
    while x > 0.0:
        x = x - 1.0
        if x > a:
            tag = 1.0
            break
        if x < 0.5:
            tag = 2.0
            break
    return x + tag * 10.0


def _int_carry_with_break(n: int, lim: int) -> int:
    k = 0
    while k < n:
        k = k + 2
        if k > lim:
            break
    return k


class _AccumulateUntil:
    def __init__(self) -> None:
        self.total = 0.0

    def step(self, x: float, cap: float) -> float:
        while x > 0.0:
            x = x - 1.0
            self.total = self.total + x
            if self.total > cap:
                break
        return self.total * 0.5


def _promoted_carry_with_break(n: float) -> float:
    k = 0
    while n > 0.0:
        n = n - 1.0
        if n < 2.0:
            break
        # The int-to-float rebind IS the promotion trigger, so the loop re-runs with a float phi.
        k = k + 0.5  # type: ignore[assignment]
    return float(k) + n


def _promoted_carry_with_continue(n: float, c: bool) -> float:
    k = 0
    while n > 0.0:
        n = n - 1.0
        if c:
            k = k + 0.5  # type: ignore[assignment]
            continue
        k = k + 1
    return float(k)


def _exits_behind_a_return_helper(x: float, y: float) -> float:
    for _ in range(1):
        if x > 0.0:
            return x  # still pending where the second loop leaves
        if y > 1.0:
            break
    for i in range(3):
        if y > float(i):
            break
        y = y + 1.0
    return y


def _exits_behind_a_return(x: float, y: float) -> float:
    return _exits_behind_a_return_helper(x, y)


class _ElideWithLoopExits:
    def __init__(self) -> None:
        self.level = 0.0

    def step(self, x: float, cap: float) -> float:
        while x > 0.0:
            x = x - 1.0
            self.level = self.level + x
            if self.level > cap:
                return self.level  # an in-loop site whose row matches the public slot's live-out
            if x < 1.0:
                break
        return self.level


def test_loop_exits_match_cpython() -> None:
    _oracle(_break_static, _X_ROWS)
    _oracle(_continue_static, _X_ROWS)
    _oracle(_break_under_residual_condition, [{"x": 5.0}, {"x": -0.5}, {"x": 0.0}, {"x": -3.0}])
    _oracle(_break_at_threshold, [{"t": 0.0}, {"t": 1.0}, {"t": 2.0}, {"t": 3.0}, {"t": 4.5}])
    _oracle(_continue_under_residual_condition, [{"x": -1.0}, {"x": 1.5}, {"x": 2.5}, {"x": 5.0}])
    _oracle(_break_then_continue, [{"x": 0.5}, {"x": 2.0}, {"x": 4.0}, {"x": 100.0}])
    # The break must snapshot its environment: the trip's end rebinds the frame's in place while the break is pending.
    _oracle(_continue_then_break, [{"x": -1.0}, {"x": 0.5}, {"x": 1.5}, {"x": 2.5}, {"x": 5.0}])
    _oracle(_continue_then_break_while, [{"x": -1.0}, {"x": 1.5}, {"x": 2.5}, {"x": 3.5}, {"x": 5.0}])
    _oracle(
        _unrolled_break_inside_residual_while,
        [{"x": 0.2, "n": 2.0}, {"x": -1.0, "n": 3.0}, {"x": 5.0, "n": 1.0}, {"x": 0.0, "n": 0.0}],
    )
    # Body-only bindings must not outlive the loop, or what joins behind it takes values that do not dominate it.
    _oracle(
        _residual_while_behind_a_return,
        [{"x": -1.0, "y": -1.0}, {"x": 1.0, "y": 5.0}, {"x": -2.0, "y": 3.0}, {"x": -1.0, "y": 2.0}],
    )


def test_residual_loop_exits_match_cpython() -> None:
    _oracle(_continue_in_residual_while, [{"x": 9.5}, {"x": 4.0}, {"x": 0.0}, {"x": -2.0}, {"x": 17.25}])
    _oracle(_early_convergence, [{"x": 8.0, "tol": 1.0}, {"x": 1.0, "tol": 2.0}, {"x": 100.0, "tol": 0.0}])
    _oracle(_int_rebind_on_continue, [{"c": True, "x": 2.0}, {"c": False, "x": 3.0}, {"c": True, "x": 0.0}])
    _oracle(_continue_only_body, [{"x": 4.0}, {"x": 0.5}, {"x": 0.0}, {"x": -1.0}])
    # The fall path never survives here, yet the continues keep a real back edge: this must stay accepted.
    _oracle(_skim_then_break, [{"x": 5.0, "n": 3.0}, {"x": 0.0, "n": 2.0}, {"x": 1.5, "n": 4.0}])
    _oracle(_mixed_exits, [{"x": 6.0, "lim": 2.0}, {"x": 3.0, "lim": 100.0}, {"x": 0.0, "lim": 1.0}])
    _oracle(_flag_on_break, [{"x": 3.5}, {"x": 0.5}, {"x": 0.0}, {"x": -2.0}])
    _oracle(_two_breaks, [{"x": 5.0, "a": 2.0}, {"x": 1.0, "a": 100.0}, {"x": 0.0, "a": 1.0}, {"x": 3.0, "a": 0.6}])
    _oracle(_int_carry_with_break, [{"n": 7, "lim": 4}, {"n": 3, "lim": 100}, {"n": 0, "lim": 1}])
    # The promote-and-rerun cycle discards a pass that already built exit lanes and terminators.
    _oracle(_promoted_carry_with_break, [{"n": 6.0}, {"n": 1.0}, {"n": 0.0}, {"n": 3.0}])
    _oracle(_promoted_carry_with_continue, [{"n": 4.0, "c": True}, {"n": 4.0, "c": False}, {"n": 0.0, "c": True}])
    # Output-row elision at an in-loop return site that shares the loop with a break.
    _oracle(_exits_behind_a_return, [{"x": 1.0, "y": 0.0}, {"x": -1.0, "y": 5.0}, {"x": -1.0, "y": 0.5}])
    _oracle(
        _ElideWithLoopExits().step,
        [{"x": 4.0, "cap": 3.0}, {"x": 2.0, "cap": 100.0}, {"x": 0.0, "cap": 1.0}, {"x": 5.0, "cap": 0.0}],
    )
    _oracle(
        _AccumulateUntil().step,
        [{"x": 3.5, "cap": 10.0}, {"x": 5.0, "cap": 4.0}, {"x": 0.0, "cap": 1.0}, {"x": 2.0, "cap": 0.5}],
    )


def _continue_and_break_interleaved(x: float, y: float) -> float:
    for _ in range(5):
        if x < y:
            x = x + 1.0
            continue
        x = x - y
        if x < 0.5:
            break
    return x


def _nested_guards(a: int, b: int) -> int:
    for i in range(5):
        if a > i:
            if b < i:
                return i
    return -1


def _calls_nested_guards(a: int, b: int) -> int:
    return _nested_guards(a, b) + 1


def _exits_to_three_targets(x: float, y: float) -> float:
    acc = 0.0
    for i in range(3):
        for j in range(3):
            if x > float(i):
                if y > float(j):
                    acc = acc + 1.0
                    continue
                if acc > 4.0:
                    return -acc
                if acc > 2.0:
                    break
            acc = acc + x
        if acc > 6.0:
            break
        if y < 0.0:
            continue
        acc = acc * 0.5
    return acc


def _calls_exits_to_three_targets(x: float, y: float) -> float:
    return _exits_to_three_targets(x, y) * 2.0


def _int_on_one_lane_of_three(x: float) -> float:
    y = 0
    for i in range(3):
        if x > float(i) + 2.0:
            y = 7
            break
        if x > float(i):
            y = y + 2
            continue
        y = x * 0.25  # type: ignore[assignment]
    return y + 0.5


def _agreed_result(x: float, n: float) -> float:
    common = x + 7.0
    while n > 0.0:
        n = n - 1.0
        if n < x:
            return common
    return common


def _reads_a_value_computed_behind_the_exits(x: float, n: float) -> float:
    return _agreed_result(x, n) * 2.0


def _agreed_range(n: int, k: int) -> range:
    stop = n + 1
    while k > 0:
        k = k - 2
        if k == 1:
            return range(stop)
    return range(stop)


def _iterates_a_range_returned_out_of_a_loop(n: int, k: int) -> int:
    total = 0
    for i in _agreed_range(n, k):
        total = total + i
    return total


def _unrolls_until_the_test_turns_residual(n: int, stop_first: bool, skip: bool) -> int:
    count = 0
    i = 0
    active = True
    while active:
        if (i == 0 and stop_first) or i == 3:
            break
        i += 1
        active = i < n
        if skip:
            continue
        count += i
    return count + i


class _ReturnsOutOfAnUnrolledLoop:
    def __init__(self) -> None:
        self.level = 0.0

    def step(self, x: float) -> float:
        for i in range(3):
            if x > float(i):
                self.level = self.level + x
                if self.level > 4.0:
                    return self.level
            if x < -1.0:
                break
            x = x - 0.5
        self.level = self.level * 0.5
        return self.level


def test_exits_behind_which_several_arms_go_on_match_cpython() -> None:
    """Through the machine too, as the oracle stops short of the optimizer; every answer is exact in the format."""
    xy: list[_Row] = [{"x": x, "y": y} for x in (-2.0, 0.25, 1.0, 2.5, 4.0, 7.5) for y in (-1.0, 0.75, 3.0)]
    options = dataclasses.replace(default_options(holoso.FloatFormat(8, 24)), wint_min=32, regalloc_effort=0)
    operator = dataclasses.replace(options.operator, ffromint=lean.ffromint())
    cases: list[tuple[Callable[[], Callable[..., float]], list[_Row]]] = [
        (lambda: _continue_and_break_interleaved, xy),
        (lambda: _calls_exits_to_three_targets, xy),
        (lambda: _calls_nested_guards, [{"a": a, "b": b} for a in (0, 1, 3, 9) for b in (-1, 0, 2, 4)]),
        (lambda: _int_on_one_lane_of_three, [{"x": x} for x in (-1.0, 0.5, 1.5, 2.5, 3.5)]),
        (
            lambda: _reads_a_value_computed_behind_the_exits,
            [{"x": 1.5, "n": 3.0}, {"x": -1.0, "n": 2.0}, {"x": 0.5, "n": 0.0}],
        ),
        (
            lambda: _iterates_a_range_returned_out_of_a_loop,
            [{"n": 3, "k": 3}, {"n": 5, "k": 4}, {"n": -2, "k": 0}],
        ),
        (
            lambda: _unrolls_until_the_test_turns_residual,
            [{"n": n, "stop_first": n == 5, "skip": n == 10} for n in (1, 2, 5, 9, 10)],
        ),
        (lambda: _ReturnsOutOfAnUnrolledLoop().step, [{"x": x} for x in (0.5, 2.5, 3.0, -2.0, 5.0)]),
    ]
    for make, rows in cases:
        _oracle(make(), rows)
        reference = make()
        model = holoso.synthesize(make(), dataclasses.replace(options, operator=operator)).numerical_model.elaborate()
        for row in rows:
            answer, *_ = model.run(*row.values())
            assert isinstance(answer, (holoso.FloatValue, holoso.IntValue))
            assert float(answer) == reference(**row), (reference, row)


def _early_return_in_an_arm(a: float, b: float) -> float:
    if a > 0.0:
        if b > 0.0:
            return a + b
        return a - b
    return -a


def _early_return_in_an_arm_with_else(a: float, b: float) -> float:
    if a > 0.0:
        if b > 0.0:
            return a + b
        return a - b
    else:
        return -a


def _early_return_before_one_result(a: float, b: float) -> float:
    if a > 0.0:
        if b < 0.0:
            return a - b
        r = a + b
    else:
        r = b - a
    return r


def _early_return_in_the_arm_that_goes_on(a: float, b: float) -> float:
    if a > 0.0:
        if b > 0.0:
            return a + b
    else:
        return -a
    return a - b


def _early_return_two_branches_deep(a: float, b: float) -> float:
    x = a
    if a > 0.0:
        if b > 0.0:
            if a > b:
                return a - b
            x = a + b
        return x
    return b


def _last_iteration_left_both_ways(a: float, b: float) -> float:
    total = a
    for _ in range(1):
        if a > b:
            if b > 0.0:
                total = total + b
                break
            total = total - b
            continue
        total = -total
    return total


def _continue_in_the_last_branch(a: float, b: float) -> float:
    total = 0.0
    for i in range(3):
        if a > float(i):
            if b > float(i):
                continue
            total = total + 1.0
        else:
            total = total + a
    return total


@pytest.mark.parametrize(
    "helper",
    [
        _early_return_in_an_arm,
        _early_return_in_an_arm_with_else,
        _early_return_before_one_result,
        _early_return_in_the_arm_that_goes_on,
        _early_return_two_branches_deep,
        _last_iteration_left_both_ways,
        _continue_in_the_last_branch,
    ],
)
def test_a_branch_whose_every_arm_leaves_collapses_into_selects(helper: Callable[[float, float], float]) -> None:
    def kernel(a: float, b: float) -> float:
        return helper(a, b) * 2.0

    result = holoso.synthesize(kernel, default_options(holoso.FloatFormat(8, 24)), name="leaves")
    assert result.latency[0] == result.latency[1], "a branch survived"
    sim = result.numerical_model.elaborate()
    for a, b in itertools.product((-1.5, 0.5, 1.5, 4.0), repeat=2):
        assert float(sim.run(a, b)[0]) == kernel(a, b), (a, b)


def test_what_follows_a_pending_exit_is_emitted_once() -> None:
    """Every trip, and every guard of the helper, adds the same few blocks, whatever exits are pending behind it."""

    def loop_blocks(trips: int) -> int:
        def kernel(x: float, y: float) -> float:
            for _ in range(trips):
                if x < y:
                    x = x + 1.0
                    continue
                x = x - y
                if x < 0.5:
                    break
            return x

        return len(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir.blocks)

    def call_blocks(guards: int) -> int:
        def helper(a: int, b: int) -> int:
            for i in range(guards):
                if a > i:
                    if b < i:
                        return i
            return -1

        def kernel(a: int, b: int) -> int:
            return helper(a, b) + 1

        return len(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir.blocks)

    for blocks in (loop_blocks, call_blocks):
        counts = [blocks(n) for n in (2, 4, 6, 8)]
        assert len({b - a for a, b in itertools.pairwise(counts)}) == 1, counts


def test_lowering_memory_grows_with_the_calls_whose_results_stay_live() -> None:
    def peak(calls: int) -> int:
        def offset(v: int) -> int:
            return v + 1

        def kernel(x: int) -> int:
            total = 0
            for y in [offset(x + i) for i in range(calls)]:
                total += y
            return total

        tracemalloc.start()
        try:
            lower(kernel, DEFAULT_UNROLL_MAX_TRIPS)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peak(800) < 3 * peak(400)  # quadratic growth would quadruple it


def _thousand_breaks(x: float) -> float:
    for _ in range(1000):
        if x < 0.5:
            break
        x = x - 1.0
    return x


def test_a_loop_of_many_breaks_builds_within_the_unroll_threshold() -> None:
    _oracle(_thousand_breaks, [{"x": 0.0}, {"x": 3.25}, {"x": 2000.0}])


# ---------------------------------------------------------------------- comprehensions


def _comp_over_sequence(x: float) -> float:
    ys = [x * s for s in (1.0, 2.0, 3.0)]
    return ys[0] + ys[1] + ys[2]


def _comp_over_vector(x: float) -> float:
    doubled = [v * 2.0 for v in np.array([x, 1.5])]
    return doubled[0] + doubled[1]  # type: ignore[no-any-return]


def _comp_over_rows(x: float) -> float:
    firsts = [row[0] for row in np.array([[x, 1.0], [2.0, 3.0]])]
    return firsts[0] * firsts[1]  # type: ignore[no-any-return]


def _nested_comp_matrix(x: float) -> float:
    m = np.array([[x * float(i) + float(j) for j in range(2)] for i in range(2)])
    return m[1, 1] - m[0, 1]  # type: ignore[no-any-return]


def _comp_over_range(x: float) -> float:
    weights = [float(k) * x for k in range(1, 4)]
    return weights[0] + weights[2]


def _comp_of_comp(x: float) -> float:
    base = [x + float(i) for i in range(2)]
    shifted = [b * 2.0 for b in base]
    return shifted[0] + shifted[1]


def _conditional_element(x: float) -> float:
    clipped = [v if v > 0.0 else 0.0 for v in (x, -x, 1.0)]
    return clipped[0] + clipped[1] + clipped[2]


def _empty_comp(x: float) -> float:
    tail: tuple[float, ...] = (1.0, 2.0)
    empty = [v for v in tail[2:]]
    return x + float(len(empty))


def test_comprehensions_match_cpython() -> None:
    for fn in (
        _comp_over_sequence,
        _comp_over_vector,
        _comp_over_rows,
        _nested_comp_matrix,
        _comp_over_range,
        _comp_of_comp,
        _conditional_element,
        _empty_comp,
    ):
        _oracle(fn, _X_ROWS)


# Just over half the expansion budget, so one body fits and two do not.
_HALF_BUDGET_ELEMENTS = 26000


def _float_carry_fits(n: int, x: float) -> float:
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + x * float(len(list(range(_HALF_BUDGET_ELEMENTS))))
        i = i + 1
    return acc


def _int_carry_promotes_then_fits(n: int, x: float) -> float:
    acc = 0  # the int seed makes the first pass assume an INT carry, so the whole body is built twice
    i = 0
    while i < n:
        acc = acc + x * float(len(list(range(_HALF_BUDGET_ELEMENTS))))  # type: ignore[assignment]
        i = i + 1
    return acc


def test_a_discarded_promote_pass_does_not_charge_the_budget() -> None:
    """
    Regression: the promote fixpoint discards what the previous pass built but kept charging its budget spend, so a
    body over half the budget was refused for the sole reason that its accumulator was seeded `0` and not `0.0`.
    The re-run kernel therefore must synthesize, to Verilog byte-identical with its float-seeded twin under the one
    module name.
    """
    options = Options(operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()), wmultiplier=18)
    fits = holoso.synthesize(_float_carry_fits, options, name="k")
    promotes = holoso.synthesize(_int_carry_promotes_then_fits, options, name="k")
    assert promotes.latency == fits.latency
    assert promotes.verilog_output.verilog == fits.verilog_output.verilog


# ---------------------------------------------------------------------- the counted for


def _counted_sum(n: int) -> int:
    s = 0
    for i in range(n):
        s = s + i
    return s


def _counted_bounds(a: int, b: int) -> int:
    s = 0
    for i in range(a, b):
        s = s + i
    return s


def _counted_down(n: int) -> int:
    s = 0
    for i in range(n, 0, -1):
        s = s + i
    return s


def _counted_step(n: int) -> int:
    s = 0
    for i in range(0, n, 3):
        s = s + i
    return s


def _counted_float_body(n: int) -> float:
    acc = 0.0
    for i in range(n):
        acc = acc + float(i)
    return acc


def _counted_carried_out(n: int) -> int:
    i = 99
    for i in range(n):
        pass
    return i


def _counted_target_rebound(n: int) -> int:
    s = 0
    for i in range(n):
        i = i * 2
        s = s + i
    return s


def _counted_break(n: int) -> int:
    s = 0
    for i in range(n):
        if i > 3:
            break
        s = s + i
    return s


def _counted_continue(n: int) -> int:
    s = 0
    for i in range(n):
        if i == 2:
            continue
        s = s + i
    return s


def _counted_nested(n: int) -> int:
    s = 0
    for i in range(n):
        for j in range(i):
            s = s + 1
    return s


def _counted_eval_once(n: int) -> int:
    r = range(n)
    n = 0
    t = 0
    for i in r:
        t = t + 1
    return t + n


def _counted_shadow(n: int) -> int:
    t = 0
    for n in range(n):
        t = t + 1
    return t


def _counted_reused_range(n: int) -> int:
    r = range(n)
    s = 0
    for i in r:
        s = s + i
    for j in r:
        s = s + 1
    return s


def _sum_over(r: range) -> int:
    s = 0
    for i in r:
        s = s + i
    return s


def _counted_helper_transport(n: int) -> int:
    return _sum_over(range(n))


def _counted_prebound_float(n: int) -> float:
    i = 0.5
    for i in range(n):
        pass
    return float(i)


def _first_square_over(n: int) -> int:
    for i in range(n):
        if i * i > 5:
            return i
    return -1


def _counted_return_in_helper(n: int) -> int:
    return _first_square_over(n) + 100


def _counted_rail_overshoot_down() -> tuple[int, int]:
    trips = 0
    last = 0
    for last in range(-8388600, -8388607, -3):
        trips = trips + 1
    return trips, last


class _CountedFromSlot:
    def __init__(self) -> None:
        self.k = 2

    def step(self, n: int) -> int:
        s = 0
        for i in range(self.k, n):
            s = s + i
        return s


def _counted_inside_residual_while(n: int, x: float) -> int:
    s = 0
    while x > 0.0:
        for i in range(n):
            s = s + i
        x = x - 1.0
    return s


def _range_from_helper_arms(c: bool) -> int:
    s = 0
    for i in _pick_range(c):
        s = s + i
    return s


def _pick_range(c: bool) -> range:
    if c:
        return range(4)
    return range(4)


def _nested_range_display() -> int:
    s = 0
    for r in [range(2), range(3)]:
        for i in r:
            s = s + i
    return s


_N_ROWS: list[_Row] = [{"n": 0}, {"n": 1}, {"n": 2}, {"n": 7}]


def test_counted_loops_match_cpython() -> None:
    _oracle(_counted_sum, _N_ROWS)
    _oracle(_counted_bounds, [{"a": 0, "b": 0}, {"a": -2, "b": 3}, {"a": 3, "b": 1}, {"a": 1, "b": 6}])
    _oracle(_counted_down, _N_ROWS)
    _oracle(_counted_step, [{"n": 0}, {"n": 1}, {"n": 3}, {"n": 10}])
    _oracle(_counted_float_body, _N_ROWS)
    _oracle(_counted_carried_out, _N_ROWS)
    _oracle(_counted_target_rebound, _N_ROWS)
    _oracle(_counted_break, [{"n": 0}, {"n": 3}, {"n": 9}])
    _oracle(_counted_continue, [{"n": 2}, {"n": 6}])
    _oracle(_counted_nested, [{"n": 0}, {"n": 1}, {"n": 4}])
    _oracle(_counted_eval_once, [{"n": 0}, {"n": 4}])
    _oracle(_counted_shadow, [{"n": 0}, {"n": 5}])
    _oracle(_counted_reused_range, [{"n": 0}, {"n": 4}])
    _oracle(_counted_helper_transport, _N_ROWS)
    _oracle(_counted_prebound_float, _N_ROWS)
    _oracle(_range_from_helper_arms, [{"c": True}, {"c": False}])
    _oracle(_nested_range_display, [{}])
    _oracle(_counted_return_in_helper, [{"n": 0}, {"n": 2}, {"n": 5}])
    _oracle(_CountedFromSlot().step, [{"n": 0}, {"n": 2}, {"n": 6}])
    _oracle(_counted_inside_residual_while, [{"n": 0, "x": 0.0}, {"n": 3, "x": 2.0}])


def _static_counted_sum() -> int:
    s = 0
    for i in range(4):
        s = s + i
    return s


def test_the_unroll_threshold_selects_the_lowering_of_a_pure_kernel() -> None:
    """
    The same kernel unrolls at or below the threshold (exact latency, no phis) and residualizes above it
    (open-ended latency, loop phis), with identical values either way; the branch-free body keeps the latency
    discriminator sound.
    """
    unrolled = holoso.synthesize(
        _static_counted_sum, Options(operator=OperatorOptions(), unroll_max_trips=4, wmultiplier=18), name="k"
    )
    counted = holoso.synthesize(
        _static_counted_sum, Options(operator=OperatorOptions(), unroll_max_trips=3, wmultiplier=18), name="k"
    )
    assert unrolled.latency == (1, 1)
    assert counted.latency[1] is None
    assert not any(line.lstrip().startswith("phi %") for line in strip_locations(unrolled.frontend_ir[-1]).splitlines())
    assert any(line.lstrip().startswith("phi %") for line in strip_locations(counted.frontend_ir[-1]).splitlines())
    assert [_as_int(v) for v in unrolled.numerical_model.elaborate().run()] == [6]
    assert [_as_int(v) for v in counted.numerical_model.elaborate().run()] == [6]


def _static_counted_target() -> int:
    for w in range(3):
        pass
    return w


def test_a_static_counted_loop_defines_its_target_after_the_loop() -> None:
    forced = holoso.synthesize(
        _static_counted_target, Options(operator=OperatorOptions(), unroll_max_trips=0, wmultiplier=18), name="k"
    )
    (out,) = forced.numerical_model.elaborate().run()
    assert _as_int(out) == 2


def _counted_rail_overshoot() -> tuple[int, int]:
    trips = 0
    last = 0
    for last in range(8388600, 8388607, 3):
        trips = trips + 1
    return trips, last


def test_a_saturating_counter_overshoot_is_unobservable() -> None:
    """The final advance saturates at the rail the kernel asked for, which must end the loop and never leak."""
    options = Options(
        operator=OperatorOptions(), wint_min=24, unroll_max_trips=0, wmultiplier=18
    )  # the bounds are 24-bit; nothing lends it
    for kernel, expected in ((_counted_rail_overshoot, [3, 8388606]), (_counted_rail_overshoot_down, [3, -8388606])):
        forced = holoso.synthesize(kernel, options, name="k")
        assert [_as_int(v) for v in forced.numerical_model.elaborate().run()] == expected


def _unused_huge_range(x: float) -> float:
    r = range(10**25)
    return x + 1.0


def test_an_unconsumed_huge_range_compiles() -> None:
    result = holoso.synthesize(
        _unused_huge_range, Options(operator=OperatorOptions(fadd=lean.fadd()), wmultiplier=18), name="k"
    )
    (out,) = result.numerical_model.elaborate().run(2.0)
    assert float(out) == 3.0


def _range_join_equal(c: bool) -> int:
    r = range(3) if c else range(3)
    s = 0
    for i in r:
        s = s + i
    return s


def _static_range_consumers() -> int:
    v = np.array(range(3))
    picked = range(5)[3]
    lo, hi = range(2)
    return int(v[2]) + picked + lo + hi + len(range(10**6))


def _returned_static_range() -> tuple[int, ...]:
    return range(3)  # type: ignore[return-value]


def test_static_ranges_decay_wherever_a_sequence_is_demanded() -> None:
    _oracle(_range_join_equal, [{"c": True}, {"c": False}])
    # `len(range(10**6))` folds to a value no 16-bit word holds, so this kernel names the width it needs.
    wide = dataclasses.replace(_MIN_OPTIONS, wint_min=24)
    result = holoso.synthesize(_static_range_consumers, wide, name="k")
    (out,) = result.numerical_model.elaborate().run()
    assert _as_int(out) == _static_range_consumers()
    returned = holoso.synthesize(_returned_static_range, _MIN_OPTIONS, name="k")
    assert [_as_int(v) for v in returned.numerical_model.elaborate().run()] == [0, 1, 2]
