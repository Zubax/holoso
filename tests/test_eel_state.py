"""
Persistent state: the installs the design admits, callable receivers, the assumed-state trim, slot typing and
promotion, early-return joins, elision across return sites, and the slot loop carries.
"""

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from jaxtyping import Float64 as Float64

import holoso
from holoso import FloatFormat, FloatType, UnsupportedConstruct
from holoso._eel import lower

from ._eeloracle import InputRow, assert_hir_matches_reference
from ._modelref import default_options, DEFAULT_UNROLL_MAX_TRIPS
from ._public import strip_locations
from . import _options as lean

type _Row = InputRow

_FMT = FloatFormat(8, 23)
_SYNTH_OPTIONS = default_options(_FMT)
_FFROMINT_OPTIONS = dataclasses.replace(
    _SYNTH_OPTIONS, operator=dataclasses.replace(_SYNTH_OPTIONS.operator, ffromint=lean.ffromint())
)


def _oracle(target: Callable[..., object], vectors: Sequence[_Row]) -> None:
    label = getattr(target, "__qualname__", "kernel")
    compared = assert_hir_matches_reference(lower(target, DEFAULT_UNROLL_MAX_TRIPS).hir, target, vectors, label=label)
    assert compared == len(vectors)


def _synthesized(target: Callable[..., object], options: holoso.Options = _SYNTH_OPTIONS) -> holoso.SynthesisResult:
    return holoso.synthesize(target, options, name="kernel")


def _residual(target: Callable[..., object], options: holoso.Options = _SYNTH_OPTIONS) -> str:
    return strip_locations(_synthesized(target, options).frontend_ir[-1])


# ---------------------------------------------------------------------- admissions


class _PlainLocalSharing:
    def __init__(self) -> None:
        self.v = np.array([1.0, 2.0])

    def step(self, x: float) -> float:
        b = self.v
        return float(b[0] + b[1]) + x


class _InstallsExplicitCopies:
    def __init__(self) -> None:
        self.x = [0.0, 0.0]
        self.p = np.zeros(2)

    def step(self, x: float) -> float:
        t = [x, 2.0 * x]
        self.x = list(t)
        self.p = np.array(t)
        return self.x[0] + float(self.p[1])


class _UnaliasedElementStores:
    def __init__(self) -> None:
        self.buf = np.zeros(3)

    def step(self, i_gain: float, x: float) -> float:
        self.buf[0] = x
        self.buf[1] = self.buf[0] * i_gain
        self.buf[2] = self.buf[2] + x
        return float(self.buf[1] + self.buf[2])


class _ReadThenElementStore:
    def __init__(self) -> None:
        self.v = np.array([1.0, 2.0])

    def step(self, x: float) -> float:
        t = self.v[1]
        self.v[0] = x
        return float(t + self.v[0])


class _PureScalarRepeatedTuple:
    def __init__(self) -> None:
        t = (0.0,)
        self.s = (t, t)

    def step(self, x: float) -> float:
        self.s = ((x,), (x,))
        return self.s[0][0]


class _HelperBuiltInstall:
    def __init__(self) -> None:
        self.x = [0.0, 0.0]

    def _make(self, x: float) -> tuple[float, float]:
        return (x, x + 1.0)

    def step(self, x: float) -> float:
        self.x = self._make(x)  # type: ignore[assignment]
        return self.x[1]


class _FreshHelperReturnStaysMutable:
    def __init__(self) -> None:
        self.y = 0.0

    def _make(self) -> np.ndarray:
        m = np.zeros(2)
        m[0] = 1.0
        return m

    def step(self, x: float) -> float:
        m2 = self._make()
        m2[1] = x
        self.y = float(m2[0] + m2[1])
        return self.y


class _PropertyFreshTensorStaysMutable:
    def __init__(self) -> None:
        self.y = 0.0

    @property
    def fresh(self) -> np.ndarray:
        return np.zeros(2)

    def step(self, x: float) -> float:
        b = self.fresh
        b[0] = x
        self.y = float(b[0])
        return self.y


def test_the_install_matrix_admissions() -> None:
    _oracle(_PlainLocalSharing().step, [{"x": 0.5}, {"x": -1.0}])
    _oracle(_InstallsExplicitCopies().step, [{"x": 1.5}, {"x": -2.0}, {"x": 0.0}])
    _oracle(_UnaliasedElementStores().step, [{"i_gain": 2.0, "x": 1.0}, {"i_gain": 0.5, "x": 3.0}])
    _oracle(_ReadThenElementStore().step, [{"x": 5.0}, {"x": -1.5}])
    _oracle(_PureScalarRepeatedTuple().step, [{"x": 2.0}, {"x": -3.0}])
    _oracle(_HelperBuiltInstall().step, [{"x": 1.0}, {"x": 4.0}])
    _oracle(_FreshHelperReturnStaysMutable().step, [{"x": 2.5}, {"x": -0.5}])
    _oracle(_PropertyFreshTensorStaysMutable().step, [{"x": 1.25}, {"x": -2.0}])


# ---------------------------------------------------------------------- callable receivers


class _CallableAccumulator:
    def __init__(self) -> None:
        self.total = 0.0
        self.gain = 0.5

    def __call__(self, x: float) -> float:
        self.total = self.total + x
        return self.total * self.gain


class _StatelessCallable:
    @staticmethod
    def __call__(x: float) -> float:
        return x * 3.0


class _CallableClassmethod:
    offset = 4.0

    @classmethod
    def __call__(cls, x: float) -> float:
        return x + cls.offset

    @classmethod
    def scaled(cls, x: float) -> float:
        return x * cls.offset


def test_a_callable_instance_is_the_call_method_of_its_class() -> None:
    # The instance and its bound `__call__` are one target, exactly as a callee spelled either way is one callee.
    by_instance = holoso.synthesize(_CallableAccumulator(), _SYNTH_OPTIONS)
    by_method = holoso.synthesize(_CallableAccumulator().__call__, _SYNTH_OPTIONS)
    assert by_instance.module_name == by_method.module_name == "_CallableAccumulator"
    assert by_instance.verilog_output.verilog == by_method.verilog_output.verilog
    assert [port.name for port in by_instance.output_ports] == ["out_0", "state_total"]
    sim, reference = by_instance.numerical_model.elaborate(), _CallableAccumulator()
    for x in (1.5, -0.25, 4.0):
        returned, total = (float(value) for value in sim.run(x))
        assert returned == reference(x) and total == reference.total
    stateless = holoso.synthesize(_StatelessCallable(), _SYNTH_OPTIONS).numerical_model.elaborate()
    assert [float(value) for value in stateless.run(2.0)] == [_StatelessCallable()(2.0)]
    by_class = holoso.synthesize(_CallableClassmethod(), _SYNTH_OPTIONS).numerical_model.elaborate()
    assert [float(value) for value in by_class.run(2.0)] == [_CallableClassmethod()(2.0)]
    # A classmethod's receiver is the class itself, so the kernel is named after it, not after `type`.
    assert holoso.synthesize(_CallableClassmethod.scaled, _SYNTH_OPTIONS).module_name == "_CallableClassmethod_scaled"


def _counting(fn: Callable[[_CountsItsCalls, float], float]) -> Callable[[_CountsItsCalls, float], float]:
    @functools.wraps(fn)
    def wrapper(self: _CountsItsCalls, x: float) -> float:
        self.calls = self.calls + 1
        return fn(self, x)

    return wrapper


class _CountsItsCalls:
    def __init__(self) -> None:
        self.calls = 0
        self.gain = 3.0

    @_counting
    def scaled(self, x: float) -> float:
        return self.gain * x

    def step(self, x: float) -> float:
        return self.scaled(x) + float(self.calls)


def test_a_wrapped_method_writes_state_from_the_wrapper_itself() -> None:
    assert "state calls: int reset 0" in _residual(_CountsItsCalls().step, _FFROMINT_OPTIONS)
    _oracle(_CountsItsCalls().step, [{"x": 1.0}, {"x": 2.5}, {"x": -1.0}])


class _ScalesItsLevel:
    def __init__(self, level: float) -> None:
        self.level = level

    def step(self, x: float) -> float:
        self.level = self.level * x
        return self.level


def test_a_numpy_float_reset_value_is_modelled_as_a_float() -> None:
    _oracle(_ScalesItsLevel(np.float64(2.0)).step, [{"x": 1.5}, {"x": -0.5}])


class _Gain(float):
    def __mul__(self, other: float) -> float:
        return 0.0


def test_a_float_subclass_reset_value_never_answers_otherwise_than_the_host() -> None:
    # Its class may redefine arithmetic, as this one does, which the hardware's plain float would not.
    try:
        lower(_ScalesItsLevel(_Gain(2.0)).step, DEFAULT_UNROLL_MAX_TRIPS)
    except UnsupportedConstruct:
        return
    _oracle(_ScalesItsLevel(_Gain(2.0)).step, [{"x": 1.5}, {"x": -0.5}])


# ---------------------------------------------------------------------- the trim


class _DeadArmWrite:
    def __init__(self) -> None:
        self.gain = 2.0

    def step(self, x: float) -> float:
        if x != x:  # statically false is not enough: the seed is syntactic, so use a residual-shaped dead arm
            pass
        if False:
            self.gain = 3.0
        return self.gain * x


class _IdentityWrite:
    def __init__(self) -> None:
        self.y = 1.5

    def step(self, x: float) -> float:
        self.y = self.y
        return self.y * x


def test_a_dead_arm_write_trims_back_to_a_frozen_constant() -> None:
    result = _synthesized(_DeadArmWrite().step)
    assert [(p.name, p.scalar_type) for p in result.output_ports] == [("out_0", FloatType(_FMT))]
    assert "2.0" in strip_locations(result.frontend_ir[-1])
    _oracle(_DeadArmWrite().step, [{"x": 3.0}])


def test_an_identity_write_keeps_its_slot() -> None:
    assert "state y: float reset 1.5" in _residual(_IdentityWrite().step)
    _oracle(_IdentityWrite().step, [{"x": 2.0}, {"x": -1.0}])


# ---------------------------------------------------------------------- slot typing across the join


class _IntSlotStaysInt:
    def __init__(self) -> None:
        self.n = 0

    def step(self, up: bool) -> int:
        if up:
            self.n = self.n + 1
        return self.n


class _IntSlotPromotesToFloat:
    def __init__(self) -> None:
        self.acc = 0

    def step(self, x: float) -> float:
        self.acc = self.acc + x  # type: ignore[assignment]
        return self.acc


class _FloatSlotAcceptsIntWrites:
    def __init__(self) -> None:
        self.y = 0.0

    def step(self, reset: bool, x: float) -> float:
        if reset:
            self.y = 0
        else:
            self.y = self.y + x
        return self.y


def test_slot_types_join_by_the_one_rule() -> None:
    _oracle(_IntSlotStaysInt().step, [{"up": True}, {"up": True}, {"up": False}])
    assert "state acc: float reset 0.0" in _residual(_IntSlotPromotesToFloat().step)
    _oracle(_IntSlotPromotesToFloat().step, [{"x": 1.5}, {"x": 2.0}])
    _oracle(_FloatSlotAcceptsIntWrites().step, [{"reset": False, "x": 2.5}, {"reset": True, "x": 1.0}])


# ---------------------------------------------------------------------- early-return joins


class _AllArmsReturn:
    def __init__(self) -> None:
        self.count = 0

    def step(self, x: float) -> float:
        self.count = self.count + 1
        if x > 0.0:
            return x
        else:
            return -x


class _MixedReturn:
    def __init__(self) -> None:
        self.peak = 0.0

    def step(self, x: float) -> float:
        if x > self.peak:
            self.peak = x
            return x
        return self.peak


def _mixed_in_helper(x: float) -> float:
    if x > 0.0:
        return x
    return -x


def _calls_mixed_helper(x: float) -> float:
    return _mixed_in_helper(x) * 2.0


def test_early_return_joins() -> None:
    _oracle(_AllArmsReturn().step, [{"x": 2.0}, {"x": -3.0}, {"x": 0.0}])
    _oracle(_MixedReturn().step, [{"x": 1.0}, {"x": 0.5}, {"x": 2.0}, {"x": 1.5}])


def _mixed_chain_helper(x: float) -> float:
    if x > 2.0:
        return x
    y = x + 1.0
    if y > 2.0:
        return y * 2.0
    return -y


def _calls_mixed_chain(x: float) -> float:
    return _mixed_chain_helper(x) * 2.0


def _helper_with_loop_return(x: float) -> float:
    for i in range(4):
        if x > float(i):
            return x + float(i)
        x = x + 0.5
    return x


def _calls_helper_with_loop_return(x: float) -> float:
    return _helper_with_loop_return(x) - 1.0


class _MixedHelperInResidualLoop:
    def __init__(self) -> None:
        self.acc = 0.0

    def step(self, x: float) -> float:
        while x > 0.0:
            x = x - _mixed_in_helper(x - 2.0) - 1.0
        self.acc = self.acc + x
        return self.acc


def test_mixed_returns_in_inlined_callees_match_cpython() -> None:
    _oracle(_calls_mixed_helper, [{"x": 2.0}, {"x": -3.0}, {"x": 0.0}])
    _oracle(_calls_mixed_chain, [{"x": 3.0}, {"x": 1.5}, {"x": 0.0}, {"x": -4.0}])
    _oracle(_calls_helper_with_loop_return, [{"x": 2.5}, {"x": 0.5}, {"x": -2.0}, {"x": -0.25}])
    _oracle(_MixedHelperInResidualLoop().step, [{"x": 3.5}, {"x": 0.5}, {"x": 6.0}, {"x": -1.0}])
    _oracle(_ContinueThenBreakSlot().step, [{"x": -1.0}, {"x": 0.5}, {"x": 1.5}, {"x": 5.0}])


def _loop_return_helper(x: float) -> float:
    while x > 0.0:
        if x > 10.0:
            return x
        x = x - 1.0
    return x


def _calls_loop_return_helper(x: float) -> float:
    return _loop_return_helper(x) + 1.0


def _halve_into_band(x: float) -> float:
    while x > 1.0:
        if x < 2.0:
            return x
        x = x * 0.5
    return x


def _return_out_of_a_loop_inside_a_loop(a: float) -> float:
    acc = a
    while acc > 3.0:
        acc = acc - _halve_into_band(acc)
    return acc


def _header_band(x: float) -> float:
    while x > 4.0:
        if x < 8.0:
            return x
        x = x * 0.5
    return x


def _return_out_of_a_loop_header(x: float) -> float:
    acc = x
    while _header_band(acc) > 0.5:
        acc = acc * 0.25
    return acc


def _static_pick(c: bool, x: float) -> int:
    while c:
        if x > 0.0:
            return 3
        c = False
    return 3


def _uses_static_pick(x: float, c: bool) -> float:
    # Both sites return the same constant, so the result must STAY static: a sequence subscript demands it.
    v = (x, x * 2.0, x * 3.0, x * 4.0)
    return v[_static_pick(c, x)]


def _returns_before_and_inside_a_loop(x: float) -> float:
    if x < 0.0:
        return -1.0
    while x > 2.0:
        if x < 4.0:
            return x * 10.0
        x = x * 0.5
    return x


def _calls_returns_before_and_inside_a_loop(x: float) -> float:
    return _returns_before_and_inside_a_loop(x) + 0.125


def _int_float_sites(x: float) -> float:
    while x > 2.0:
        if x < 4.0:
            return 7
        x = x * 0.5
    return x


def _calls_int_float_sites(x: float) -> float:
    return _int_float_sites(x) * 2.0


def _pair_helper(x: float) -> tuple[float, float]:
    n = 0.0
    while x > 2.0:
        if x < 4.0:
            return x, n
        x = x * 0.5
        n = n + 1.0
    return x, n


def _calls_pair_helper(x: float) -> float:
    lo, count = _pair_helper(x)
    return lo + count * 100.0


def _exits_and_return_helper(x: float, cap: float) -> float:
    hits = 0.0
    while x > 0.0:
        x = x - 1.0
        if hits > cap:
            return hits * 1000.0
        if x > 6.0:
            hits = hits + 2.0
            continue
        if x < 1.0:
            break
        hits = hits + 1.0
    return hits + x


def _calls_exits_and_return(x: float, cap: float) -> float:
    return _exits_and_return_helper(x, cap) - 0.5


def _nested_loops_helper(x: float, n: float) -> float:
    while n > 0.0:
        n = n - 1.0
        y = x + n
        while y > 1.0:
            if y < 2.0:
                return y + n * 10.0
            y = y * 0.5
    return -n


def _calls_nested_loops(x: float, n: float) -> float:
    return _nested_loops_helper(x, n) + 0.25


def _outer_band(x: float) -> float:
    while x > 4.0:
        if x < 8.0:
            return _halve_into_band(x) + 1.0
        x = x * 0.5
    return _halve_into_band(x)


def _calls_returns_out_of_nested_loops(x: float) -> float:
    return _outer_band(x) * 2.0


def _return_then_call(x: float, y: float) -> float:
    for _ in range(1):
        if x > 0.0:
            return x
        if y > 1.0:
            break
    return _halve_into_band(y) + 0.5


def _calls_return_then_call(x: float, y: float) -> float:
    return _return_then_call(x, y)


def test_returns_inside_callee_residual_loops_match_cpython() -> None:
    _oracle(_calls_loop_return_helper, [{"x": 15.0}, {"x": 5.0}, {"x": 0.0}, {"x": -3.0}, {"x": 10.5}])
    _oracle(_return_out_of_a_loop_inside_a_loop, [{"a": 20.0}, {"a": 3.0}, {"a": 3.5}, {"a": 100.0}])
    _oracle(_return_out_of_a_loop_header, [{"x": 40.0}, {"x": 0.4}, {"x": 4.0}, {"x": 1000.0}])
    _oracle(_uses_static_pick, [{"x": 2.0, "c": True}, {"x": -1.0, "c": True}, {"x": 2.0, "c": False}])
    _oracle(_calls_returns_before_and_inside_a_loop, [{"x": -5.0}, {"x": 1.0}, {"x": 3.0}, {"x": 50.0}])
    _oracle(_calls_int_float_sites, [{"x": 3.0}, {"x": 1.0}, {"x": 64.0}])
    _oracle(_calls_pair_helper, [{"x": 3.0}, {"x": 1.5}, {"x": 80.0}, {"x": -2.0}])
    _oracle(
        _calls_exits_and_return,
        [{"x": 10.0, "cap": 3.0}, {"x": 10.0, "cap": 100.0}, {"x": 4.0, "cap": 0.0}, {"x": 0.0, "cap": 1.0}],
    )
    _oracle(_calls_nested_loops, [{"x": 1.5, "n": 3.0}, {"x": 0.5, "n": 2.0}, {"x": 8.0, "n": 1.0}])
    _oracle(_calls_returns_out_of_nested_loops, [{"x": 20.0}, {"x": 5.0}, {"x": 0.5}, {"x": 100.0}])
    _oracle(_calls_return_then_call, [{"x": 1.0, "y": 8.0}, {"x": -1.0, "y": 8.0}, {"x": -1.0, "y": 0.5}])


class _ReturnInResidualLoop:
    def __init__(self) -> None:
        self.y = 0.0

    def step(self, x: float) -> float:
        while x > 0.0:
            if x > 10.0:
                return x
            x = x - 1.0
        return x


class _UnreachedStoreUnderNestedLoops:
    def __init__(self) -> None:
        self._track = False
        self.peak = 0.0
        self.total = 0.0

    def _settle(self, x: float) -> float:
        while x > 1.0:
            x = x * 0.5
            if self._track:
                self.peak = x
        return x

    def step(self, x: float) -> float:
        while x > 4.0:
            x = x - self._settle(x)
        self.total = self.total + x
        return x


class _UnreachedStoreBehindAReturn:
    def __init__(self) -> None:
        self.enabled = False
        self.index = 0

    def _settle(self, n: int) -> None:
        while n > 0:
            if self.enabled:
                self.index = n
            n -= 1

    def step(self, n: int, early: bool) -> int:
        self.index = 1
        while n > 0:
            output = (10, 20)[self.index]
            n -= 1
            if early:
                self._settle(n)
                return output
        return 0


class _ReturnsAVoidCall:
    def __init__(self) -> None:
        self.value = 0

    def _assign(self, value: int) -> None:
        self.value = value

    def _conditional(self, enable: bool, value: int) -> None:
        if enable:
            return self._assign(value)

    def update(self, enable: bool, value: int) -> int:
        self._conditional(enable, value)
        return self.value


def test_returning_a_void_call_is_returning_nothing() -> None:
    _oracle(_ReturnsAVoidCall().update, [{"enable": True, "value": 7}, {"enable": False, "value": 9}])


class _SlotCommitAtLoopReturn:
    def __init__(self) -> None:
        self.hits = 0.0

    def step(self, x: float) -> float:
        while x > 0.0:
            if x > 10.0:
                self.hits = self.hits + 1.0
                return x
            x = x - 1.0
        return x


class _PromotedCarryWithLoopReturn:
    """
    The INT carry assumption meets a FLOAT back value (`k + 0.5`), so the body pass is discarded and
    re-run; the return site committed by the discarded pass must not poison the output table or the
    elision bookkeeping. Both sites return the public slot itself, so both must stay ELIDED.
    """

    def __init__(self) -> None:
        self.y = 0.0

    def step(self, x: float) -> float:
        k = 0
        while x > 0.0:
            if x > 10.0:
                self.y = x
                return self.y
            k = k + 0.5  # type: ignore[assignment]  # the int-to-float rebind IS the promotion trigger
            x = x - 1.0
        self.y = k
        return self.y


class _ContinueThenBreakSlot:
    def __init__(self) -> None:
        self.found = 0.0

    def step(self, x: float) -> float:
        for i in range(3):
            if x > float(i):
                continue
            self.found = float(i) * 10.0 + 1.0
            break
        return self.found


def test_returns_inside_residual_loops_match_cpython() -> None:
    _oracle(_ReturnInResidualLoop().step, [{"x": 12.0}, {"x": 3.5}, {"x": 0.0}, {"x": 20.0}, {"x": -1.0}])
    _oracle(_UnreachedStoreUnderNestedLoops().step, [{"x": 12.0}, {"x": 3.5}, {"x": 100.0}, {"x": -1.0}])
    # The outer loop indexes with the slot, so it must stay static there.
    rows: list[_Row] = [
        {"n": 1, "early": True},
        {"n": 0, "early": True},
        {"n": 3, "early": False},
        {"n": 3, "early": True},
    ]
    _oracle(_UnreachedStoreBehindAReturn().step, rows)
    _oracle(_SlotCommitAtLoopReturn().step, [{"x": 12.0}, {"x": 3.5}, {"x": 15.0}, {"x": 0.0}])
    _oracle(_PromotedCarryWithLoopReturn().step, [{"x": 12.0}, {"x": 5.5}, {"x": 0.0}, {"x": 11.0}])
    result = _synthesized(_PromotedCarryWithLoopReturn().step)
    assert [p.name for p in result.output_ports] == ["state_y"]


# ---------------------------------------------------------------------- slots as residual-loop carries


class _TensorSlotLoopCarry:
    def __init__(self) -> None:
        self.acc = np.zeros(2)

    def step(self, x: float) -> float:
        while x > 0.0:
            self.acc[0] = self.acc[0] + x
            self.acc[1] = self.acc[1] + 1.0
            x = x - 1.0
        return float(self.acc[0] + self.acc[1])


def test_a_tensor_slot_carries_leafwise_through_a_residual_loop() -> None:
    _oracle(_TensorSlotLoopCarry().step, [{"x": 3.5}, {"x": 0.0}, {"x": 1.5}])


# ---------------------------------------------------------------------- elision across sites


class _ElisionKilledByDisagreeingSite:
    def __init__(self) -> None:
        self.y = 0.0

    def step(self, x: float) -> float:
        if x > 0.0:
            self.y = x
            return self.y
        return 100.0


def test_a_returned_leaf_matching_a_public_slot_at_every_site_elides_and_only_then() -> None:
    agreeing = _synthesized(_MixedReturn().step)  # every site returns the peak slot's live-out
    assert [(p.name, p.scalar_type) for p in agreeing.output_ports] == [("state_peak", FloatType(_FMT))]
    disagreeing = _synthesized(_ElisionKilledByDisagreeingSite().step)
    assert [(p.name, p.scalar_type) for p in disagreeing.output_ports] == [
        ("out_0", FloatType(_FMT)),
        ("state_y", FloatType(_FMT)),
    ]
    model = disagreeing.numerical_model.elaborate()
    assert [[float(v) for v in model.run(x)] for x in (2.0, -1.0)] == [[2.0, 2.0], [100.0, 2.0]]


# ---------------------------------------------------------------------- promotion, joins and state disjointness


class _PromotionIsLeafGranular:
    def __init__(self) -> None:
        self._pair = (0, 9007199254740993)

    def step(self, x: float) -> bool:
        self._pair = (x, self._pair[1])  # type: ignore[assignment]
        return self._pair[1] == 9007199254740992


class _TransientTypeChangesDoNotPromote:
    def __init__(self) -> None:
        self._n = 9007199254740993

    def step(self, x: float) -> bool:
        out = self._n == 9007199254740992
        self._n = x  # type: ignore[assignment]
        self._n = 9007199254740993
        return out


class _HelperBranchReadsCurrentState:
    def __init__(self) -> None:
        self._y = 1.0

    def _choose(self, positive: bool) -> float:
        if positive:
            z = self._y
        else:
            z = -self._y
        return z

    def step(self, positive: bool, x: float) -> float:
        self._y = x
        return self._choose(positive)


def test_promotion_is_leaf_granular_and_judged_at_the_commit() -> None:
    _oracle(_PromotionIsLeafGranular().step, [{"x": 1.0}, {"x": 2.5}])
    _oracle(_TransientTypeChangesDoNotPromote().step, [{"x": 1.5}, {"x": 0.5}])


def test_a_helper_branch_reads_the_current_slot_values() -> None:
    _oracle(
        _HelperBranchReadsCurrentState().step,
        [{"positive": True, "x": 3.0}, {"positive": False, "x": -2.0}, {"positive": True, "x": 0.5}],
    )


class _ReturnsStateCopy:
    def __init__(self) -> None:
        self._buf = np.zeros(2)

    def step(self, x: float) -> "Float64[np.ndarray, '2']":
        self._buf[0] = x
        self._buf[1] = self._buf[1] + x
        return np.array(self._buf)


def test_a_copy_of_a_state_aggregate_is_returnable() -> None:
    _oracle(_ReturnsStateCopy().step, [{"x": 1.5}, {"x": -0.5}, {"x": 2.0}])


class _ChainedStateReadModifyWrite:
    def __init__(self) -> None:
        self.m = np.zeros((2, 2))

    def step(self, x: float) -> float:
        self.m[0][0] = self.m[0][0] + x
        return float(self.m[0, 0])


class _SelectorMutatesState:
    def __init__(self) -> None:
        self.stats = (np.array([1.0, 2.0]), np.array([0.0, 0.0]))

    def record(self, x: float) -> int:
        self.stats[1][0] = x
        return 0

    def step(self, x: float) -> float:
        taken = self.stats[:1][self.record(x)]
        return float(taken[0]) + float(self.stats[1][0])


def test_a_computed_selector_runs_after_the_prefix_it_subscripts() -> None:
    # CPython takes `self.stats[:1]` before it calls `record`, which updates an array outside that slice.
    _oracle(_SelectorMutatesState().step, [{"x": 3.5}, {"x": -1.0}])


def test_a_state_element_store_reads_its_own_element_through_the_same_path() -> None:
    # The row `self.m[0]` read on the way to `self.m[0][0]` is held by no handle, so the store after it is admitted.
    _oracle(_ChainedStateReadModifyWrite().step, [{"x": 1.5}, {"x": -0.25}, {"x": 3.0}])


class _SiblingTensorKeepsIntPrecision:
    def __init__(self) -> None:
        self._s = (0, np.array([9007199254740993], dtype=np.int64))

    def step(self, x: float) -> bool:
        out = self._s[1][0] == 9007199254740992
        self._s = (x, np.array([9007199254740993]))  # type: ignore[assignment]
        return bool(out)


def _one_arm_return_with_else_binding(c: bool, x: float, /) -> float:
    if c:
        return x
    else:
        y = x + 1.0
    return y


class _ScalarSlotPromotesInResidualLoop:
    def __init__(self) -> None:
        self.acc = 0

    def step(self, x: float) -> float:
        while x > 0.0:
            self.acc = self.acc + x  # type: ignore[assignment]
            x = x - 1.0
        return float(self.acc)


def test_promoting_one_leaf_leaves_sibling_tensor_resets_exact() -> None:
    _oracle(_SiblingTensorKeepsIntPrecision().step, [{"x": 1.5}, {"x": 2.0}])


def test_a_one_arm_return_leaves_the_surviving_arms_bindings_live() -> None:
    _oracle(_one_arm_return_with_else_binding, [{"c": True, "x": 5.0}, {"c": False, "x": 5.0}])


def test_a_scalar_slot_promotes_across_a_residual_loop_back_edge() -> None:
    _oracle(_ScalarSlotPromotesInResidualLoop().step, [{"x": 0.0}, {"x": 2.5}, {"x": 1.0}])


class _SelfInstallNoOp:
    def __init__(self) -> None:
        self.v = [0.0]

    def step(self, x: float) -> float:
        self.v = self.v
        return self.v[0] + x


def test_rebinding_an_attribute_to_its_own_tree_is_a_no_op() -> None:
    _oracle(_SelfInstallNoOp().step, [{"x": 2.0}, {"x": -1.0}])


class _PromotedExactReset:
    def __init__(self) -> None:
        self._n = 3

    def step(self, x: float) -> float:
        self._n = self._n + x  # type: ignore[assignment]
        return self._n


class _TrimClearsConservativePromotion:
    def __init__(self) -> None:
        self._n = 5
        self._gate = False

    def step(self, up: bool) -> float:
        if self._gate:
            self._n = 0.5  # type: ignore[assignment]
        if False:
            self._gate = True
        if up:
            self._n = self._n + 1
        return float(self._n)


def test_a_promoted_slot_converts_its_int_reset_to_the_exact_float_image() -> None:
    _oracle(_PromotedExactReset().step, [{"x": 0.5}, {"x": 1.0}])


def test_a_trim_retires_promotions_made_under_the_conservative_assumption() -> None:
    assert "state _n: int reset 5" in _residual(_TrimClearsConservativePromotion().step, _FFROMINT_OPTIONS)
    _oracle(_TrimClearsConservativePromotion().step, [{"up": True}, {"up": False}, {"up": True}])


class _TransientLoopFloatRestoredToInt:
    def __init__(self) -> None:
        self._n = 0

    def step(self, x: float) -> bool:
        out = self._n == 9007199254740992
        while x > 0.0:
            self._n = x  # type: ignore[assignment]
            x = x - 1.0
        self._n = 9007199254740993
        return out


def test_a_transient_loop_float_does_not_promote_a_slot_restored_to_int() -> None:
    _oracle(_TransientLoopFloatRestoredToInt().step, [{"x": 1.0}, {"x": 0.0}])


class _PromotedSlotElisionCandidate:
    def __init__(self) -> None:
        self.n = 0

    def step(self, c: bool, x: float) -> float:
        if c:
            self.n = x  # type: ignore[assignment]
        return float(self.n)


def test_a_promoted_slot_never_claims_the_elision() -> None:
    _oracle(_PromotedSlotElisionCandidate().step, [{"c": False, "x": 1.5}, {"c": True, "x": 2.5}])
    assert [p.name for p in _synthesized(_PromotedSlotElisionCandidate().step).output_ports] == ["out_0", "state_n"]


class _ParameterNamedLikeAStatePort:
    def __init__(self) -> None:
        self.s = 0.0

    def step(self, state_s: float) -> float:
        self.s = self.s + state_s
        return self.s


def test_a_parameter_spelled_like_a_state_port_is_not_a_collision() -> None:
    # Parameters reach the interface as `in_<name>`, so nothing a parameter is called can collide with a `state_`
    # port; a name that merely looks like one is an ordinary parameter.
    result = _synthesized(_ParameterNamedLikeAStatePort().step)
    assert [port.name for port in result.input_ports] == ["in_state_s"]
    assert [port.name for port in result.output_ports] == ["state_s"]
    sim, ref = result.numerical_model.elaborate(), _ParameterNamedLikeAStatePort()
    for x in (2.0, -1.0, 0.5):
        assert float(sim.run(x)[0]) == ref.step(x), f"x={x}"


# Each kernel reaches one state array or component through two handles and stores through one of them, so CPython's
# answer over a transaction sequence shows the aliasing. The compiler may refuse any of them, but must never build one
# that answers otherwise.


class _StateAliasedByALocal:
    def __init__(self) -> None:
        self.v = np.zeros(2)

    def step(self, x: float) -> float:
        held = self.v
        self.v[0] = self.v[0] + x
        return float(held[0])


class _StateAliasedByAGetter:
    def __init__(self) -> None:
        self.v = np.zeros(2)

    def view(self) -> Float64[np.ndarray, "2"]:
        return self.v

    def step(self, x: float) -> float:
        held = self.view()
        self.v[0] = self.v[0] + x
        return float(held[0])


class _StateInstalledAsTwoHandles:
    def __init__(self) -> None:
        self.pair = (np.zeros(1), np.zeros(1))

    def step(self, x: float) -> float:
        before = float(self.pair[1][0])
        fresh = np.array([x])
        self.pair = (fresh, fresh)
        self.pair[0][0] = x + 1.0
        return before + float(self.pair[1][0])


class _Counter:
    def __init__(self) -> None:
        self.total = 0.0


class _ComponentOnTwoPaths:
    def __init__(self) -> None:
        self.first = _Counter()
        self.second = self.first

    def step(self, x: float) -> float:
        self.first.total = self.first.total + x
        return self.second.total


_SHARED_BUFFER = np.zeros(1)


class _StateAliasingAGlobal:
    def __init__(self) -> None:
        self.v = _SHARED_BUFFER

    def step(self, x: float) -> float:
        self.v[0] = self.v[0] + x
        return float(_SHARED_BUFFER[0])


class _ArrayWrittenAfterItsInstall:
    def __init__(self) -> None:
        self.v = np.array([1.0, 2.0])

    def step(self, x: float) -> float:
        v = np.array([x, 2.0])
        self.v = v
        v[0] = 5.0
        return self.v[0]  # type: ignore[no-any-return]


class _CallWritesTheAugmentedTarget:
    def __init__(self) -> None:
        self.s = 1.0

    def _double(self, x: float) -> float:
        self.s = self.s * 2.0
        return x

    def step(self, x: float) -> float:
        self.s += self._double(x)
        return self.s * 1.5


class _SelectorWritesTheArrayItSelectsFrom:
    def __init__(self) -> None:
        self.v = np.array([1.0, 2.0])

    def _poke(self, x: float) -> int:
        self.v[0] = x
        return 0

    def step(self, x: float) -> float:
        return float(self.v[self._poke(x)]) + 0.5


class _ClampsItsStores:
    def __init__(self) -> None:
        self.s = 0.0

    def __setattr__(self, name: str, value: float) -> None:
        object.__setattr__(self, name, max(-1.0, min(1.0, value)))

    def step(self, x: float) -> float:
        self.s = self.s + x
        return self.s * 2.0


class _ScalesItsReads:
    def __init__(self) -> None:
        self.gain = 2.0

    def __getattribute__(self, name: str) -> Any:
        found = object.__getattribute__(self, name)
        return found * 10.0 if name == "gain" else found

    def step(self, x: float) -> float:
        return float(x * self.gain)


@pytest.mark.parametrize(
    "component",
    [
        _StateAliasedByALocal,
        _StateAliasedByAGetter,
        _StateInstalledAsTwoHandles,
        _ComponentOnTwoPaths,
        _ArrayWrittenAfterItsInstall,
        _CallWritesTheAugmentedTarget,
        _SelectorWritesTheArrayItSelectsFrom,
        _ClampsItsStores,
        _ScalesItsReads,
    ],
    ids=lambda component: component.__name__,
)
def test_a_component_never_answers_otherwise_than_the_host(component: Callable[[], object]) -> None:
    try:
        lower(getattr(component(), "step"), DEFAULT_UNROLL_MAX_TRIPS)
    except UnsupportedConstruct:
        return
    _oracle(getattr(component(), "step"), [{"x": 1.5}, {"x": -0.25}, {"x": 2.0}])


def test_state_aliasing_a_global_never_answers_otherwise_than_the_host() -> None:
    _SHARED_BUFFER[0] = 0.0
    try:
        lower(_StateAliasingAGlobal().step, DEFAULT_UNROLL_MAX_TRIPS)
    except UnsupportedConstruct:
        return
    _oracle(_StateAliasingAGlobal().step, [{"x": 1.5}, {"x": -0.25}])
