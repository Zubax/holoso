"""
The call machinery, driven black-box through the differential oracle wherever the behavior is observable:
registry identity dispatch (every spelling, and the typed lowering each operand domain selects), user-function
inlining with CPython signature binding, and the pow one-behavior rule. Typed-lowering facts are pinned on public
artifacts: pooled-module sets in the emitted Verilog and location-stripped `frontend_ir[-1]` text.
"""

import functools
import importlib
import math
import operator
import subprocess
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float64

import holoso
from holoso import (
    OperatorOptions,
    Options,
)
from holoso._eel import lower
from holoso._eel._desugar import desugar
from holoso._eel._pe import partial_evaluate

from ._modelref import DEFAULT_UNROLL_MAX_TRIPS, instantiated_modules
from holoso._eel._print import print_eel
from holoso._hir._evaluate import HirEvaluator

from ._eeloracle import assert_hir_matches_reference
from ._public import strip_locations
from . import _options as lean

type _Row = Mapping[str, float | bool | int]

_NEVER = False

_INT_ONLY = Options(operator=OperatorOptions(), wmultiplier=18)
_FADD = Options(operator=OperatorOptions(fadd=lean.fadd()), wmultiplier=18)
_FMUL = Options(operator=OperatorOptions(fmul=lean.fmul()), wmultiplier=18)
_FADD_FMUL = Options(operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()), wmultiplier=18)
_FMUL_FDIVSQRT = Options(operator=OperatorOptions(fmul=lean.fmul(), fdivsqrt=lean.fdivsqrt()), wmultiplier=18)
_CONVERSIONS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fcmp=lean.fcmp(),
        frint=lean.frint(),
        ffromint=lean.ffromint(),
    ),
    wmultiplier=18,
)
_GENERAL_POW = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fcmp=lean.fcmp(),
        fexp2=lean.fexp2(),
        flog2=lean.flog2(),
        fmul_ilog2=lean.fmul_ilog2(),
        frint=lean.frint(),
        ffromint=lean.ffromint(),
    ),
    wmultiplier=18,
)


class _Inner:
    def __init__(self) -> None:
        self.gain = 4.0


class _SlottedDelegate:
    __slots__ = ("_inner",)
    gain = 1.0

    def __init__(self, inner: _Inner) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


_DELEGATE = _SlottedDelegate(_Inner())


def _reads_a_delegating_capture(x: float) -> float:
    return x * _DELEGATE.gain


def test_a_slotted_capture_delegating_missing_attributes_reads_its_own() -> None:
    # The delegate has no `__dict__`, so asking it for one reaches `__getattr__`, which answers with the inner object's.
    _oracle(_reads_a_delegating_capture, [{"x": 2.0}, {"x": -0.5}])


def _oracle(fn: Callable[..., object], vectors: Sequence[_Row]) -> None:
    compared = assert_hir_matches_reference(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, fn, vectors, label=fn.__name__)
    assert compared == len(vectors)


def _residual_text(fn: Callable[..., object]) -> str:
    assert isinstance(fn, types.FunctionType)
    return print_eel(partial_evaluate(desugar(fn), fn, None, DEFAULT_UNROLL_MAX_TRIPS))


def _residual(fn: Callable[..., object], options: Options) -> str:
    return strip_locations(holoso.synthesize(fn, options, name="k").frontend_ir[-1])


# ---------------------------------------------------------------------- intrinsics


_sqrt_alias = math.sqrt


def _aliased_intrinsic(x: float) -> float:
    return _sqrt_alias(x)


def test_callee_dispatch_is_identity_not_spelling() -> None:
    _oracle(_aliased_intrinsic, [{"x": 4.0}, {"x": 2.25}])
    assert "fsqrt" in _residual(_aliased_intrinsic, _GENERAL_POW)


def sqrt(v: float) -> float:
    return v + 1.0


def _shadowing_user_function(x: float) -> float:
    return sqrt(x)


def test_a_user_function_spelled_like_a_library_one_inlines_as_user_code() -> None:
    _oracle(_shadowing_user_function, [{"x": 4.0}, {"x": -1.0}])
    assert "fsqrt" not in _residual(_shadowing_user_function, _FADD)


def _sqrt_of_int(n: int) -> float:
    return math.sqrt(n)


def test_intrinsic_operands_promote_per_signature() -> None:
    _oracle(_sqrt_of_int, [{"n": 4}, {"n": 2}, {"n": 0}])


# ---------------------------------------------------------------------- typed library dispatch


def _abs_of_int(n: int) -> int:
    return abs(n)


def _abs_of_int_composes_with_the_integer_operators(n: int) -> int:
    return abs(n) % 3


def _min_max_of_ints(a: int, b: int) -> int:
    return min(a, b) * 10 + max(a, b)


def _sign_of_int(n: int) -> int:
    return int(np.sign(n))


def test_a_symbol_whose_python_answer_is_an_integer_lowers_over_integers() -> None:
    """Regression: every entry named a float operator, so a runtime integer promoted and came back a float."""
    _oracle(_abs_of_int, [{"n": -3}, {"n": 0}, {"n": 7}])
    _oracle(_abs_of_int_composes_with_the_integer_operators, [{"n": -8}, {"n": 5}])
    _oracle(_min_max_of_ints, [{"a": 3, "b": 5}, {"a": 5, "b": 3}, {"a": -4, "b": -4}])
    _oracle(_sign_of_int, [{"n": -9}, {"n": 0}, {"n": 2}])
    # Building on a machine with no float lane configured proves the integer lowering; the compare-and-select
    # population is pinned in test_int_selection.
    holoso.synthesize(_min_max_of_ints, _INT_ONLY, name="k")


def _fabs_of_int(n: int) -> float:
    return math.fabs(n)


def _rint_of_int(n: int) -> float:
    return np.rint(n)  # type: ignore[no-any-return]


def _mixed_min(a: int, x: float) -> float:
    return min(a, x)


def test_a_float_answering_spelling_keeps_its_own_domain() -> None:
    """Each is its own symbol, answering a float of an integer, where `round` answers the integer itself."""
    _oracle(_fabs_of_int, [{"n": -3}, {"n": 4}])
    assert "int_to_float(n)" in _residual(_fabs_of_int, _CONVERSIONS)
    assert "fround<NEAREST_EVEN>(" in _residual(_rint_of_int, _CONVERSIONS)
    _oracle(_mixed_min, [{"a": 3, "x": 5.5}, {"a": 7, "x": -1.25}])  # one float operand takes the whole call to floats


def _math_roundings_of_a_float(x: float) -> tuple[int, int, int, int]:
    return math.floor(x), math.ceil(x), math.trunc(x), round(x)


def _numpy_roundings_of_a_float(x: float) -> tuple[float, float, float, float]:
    return float(np.floor(x)), float(np.ceil(x)), float(np.trunc(x)), float(np.round(x))


def _floor_consumed_as_a_float(x: float) -> float:
    return math.floor(x)


def test_a_rounding_answers_what_its_own_spelling_answers() -> None:
    """math.floor/ceil/trunc and round of a float answer an int; the numpy spellings of the same answer a float."""
    vectors = [{"x": 2.5}, {"x": -2.5}, {"x": 3.7}, {"x": -0.5}, {"x": 4.0}]
    _oracle(_math_roundings_of_a_float, vectors)
    _oracle(_numpy_roundings_of_a_float, vectors)
    assert "float_to_int" not in _residual(_numpy_roundings_of_a_float, _CONVERSIONS)
    # The cast costs nothing where a float consumes the result: it reduces back to the bare rounder, so even
    # with every conversion operator configured the machine instantiates nothing but the rounder.
    assert instantiated_modules(holoso.synthesize(_floor_consumed_as_a_float, _CONVERSIONS, name="k")) == {"rint"}


def _dot_of_static_ints(x: float) -> float:
    return float(np.dot(2, 3)) + x


def test_an_array_composite_answers_the_product_numpy_defines_for_two_scalars() -> None:
    _oracle(_dot_of_static_ints, [{"x": 1.5}])


# ---------------------------------------------------------------------- module constants


def _pi_scaled(x: float) -> float:
    return math.pi * x + math.tau


def test_module_constants_snapshot_through_attribute_reads() -> None:
    _oracle(_pi_scaled, [{"x": 1.0}, {"x": -2.5}])
    assert "env" not in _residual(_pi_scaled, _FADD_FMUL)


# ---------------------------------------------------------------------- pow: one behavior under every spelling


def _pow_op(a: float, b: float) -> float:
    return a**b  # type: ignore[no-any-return]


def _pow_builtin(a: float, b: float) -> float:
    return pow(a, b)  # type: ignore[no-any-return]


def _pow_math(a: float, b: float) -> float:
    return math.pow(a, b)


def _pow_np(a: float, b: float) -> float:
    return np.power(a, b)  # type: ignore[no-any-return]


def _body(fn: Callable[..., object]) -> str:
    return _residual_text(fn).split("\n", 1)[1]


def test_every_pow_spelling_is_one_behavior() -> None:
    reference = _body(_pow_op)
    assert reference == _body(_pow_builtin) == _body(_pow_math) == _body(_pow_np)
    _oracle(_pow_op, [{"a": 3.0, "b": 2.5}, {"a": 2.0, "b": 5.0}, {"a": 0.5, "b": -2.0}])


def _int_pair_pow(a: int, b: int) -> float:
    return pow(a, b)  # type: ignore[no-any-return]


def _int_pair_np_power(a: int, b: int) -> float:
    return np.power(a, b)  # type: ignore[no-any-return]


def test_spelled_int_pairs_ride_the_same_float_lane_as_the_operator() -> None:
    _oracle(_int_pair_pow, [{"a": 3, "b": 2}, {"a": 2, "b": 5}, {"a": 2, "b": -1}])
    _oracle(_int_pair_np_power, [{"a": 3, "b": 2}, {"a": 2, "b": 5}])


def _static_pow_conforms(x: float) -> float:
    return math.pow(2, 3) + x


def test_static_int_operands_of_a_float_stub_fold_to_the_float_image() -> None:
    _oracle(_static_pow_conforms, [{"x": 0.0}, {"x": 1.5}])
    assert "8.0" in _residual(_static_pow_conforms, _FADD)


def _neg_base_float_exponent(x: float) -> float:
    return (-2.0) ** 6.0 + x  # type: ignore[no-any-return]


def _neg_base_int_exponent(x: float) -> float:
    return (-2.0) ** 6 + x


def _dead_static_pow_fault(x: float) -> float:
    y = (-8.0) ** 0.5  # noqa: F841
    return x


def _neg_base_odd_exponent(x: float) -> float:
    return (-2.0) ** 7.0 + x  # type: ignore[no-any-return]


def test_static_negative_base_powers_fold_through_the_stub_parity_lane() -> None:
    """The stub honors integer exponents of negative bases (sign by parity); the fractional case is complex."""
    _oracle(_neg_base_float_exponent, [{"x": 0.0}, {"x": 1.0}])
    assert "64.0" in _residual(_neg_base_float_exponent, _FADD)
    _oracle(_neg_base_int_exponent, [{"x": 0.0}, {"x": 1.0}])
    assert "64.0" in _residual(_neg_base_int_exponent, _FADD)
    _oracle(_neg_base_odd_exponent, [{"x": 0.0}, {"x": 1.0}])
    assert "-128.0" in _residual(_neg_base_odd_exponent, _FADD)
    _oracle(_dead_static_pow_fault, [{"x": 3.5}])


def _pow_static_int_pair(n: int) -> int:
    return (2**3) // 3 + n


def _pow_static_negative_exponent(x: float) -> float:
    return 2**-1 + x


def _pow_runtime_base_static_exponent(x: float) -> float:
    return x**3


def _pow_runtime_base_negative_exponent(x: float) -> float:
    return x**-2


def _pow_runtime_int_base(n: int) -> int:
    return n**2


def _pow_runtime_exponent(x: float, n: int) -> float:
    return x**n


def test_the_pow_table_selects_a_lowering_per_operand_position() -> None:
    """
    One entry, four lowerings, chosen by the type AND the binding time/sign of each position independently.
    Each lane is pinned publicly: a lean operator set that builds proves no other lane was needed (a missing
    operator refuses by name), and the pooled-module set names the hardware the lane selected.
    """
    _oracle(_pow_static_int_pair, [{"n": 0}, {"n": 5}])
    assert "iadd(2, n)" in _residual(_pow_static_int_pair, _INT_ONLY)  # the fold stayed integral, so `//` accepted it
    _oracle(_pow_static_negative_exponent, [{"x": 0.0}, {"x": 1.5}])
    assert "0.5" in _residual(_pow_static_negative_exponent, _FADD)
    assert instantiated_modules(holoso.synthesize(_pow_runtime_base_static_exponent, _FMUL, name="k")) == {"mul"}
    assert instantiated_modules(holoso.synthesize(_pow_runtime_base_negative_exponent, _FMUL_FDIVSQRT, name="k")) == {
        "mul",
        "divsqrt",
    }
    holoso.synthesize(_pow_runtime_int_base, _INT_ONLY, name="k")  # a runtime int base stays integral, as in CPython
    assert instantiated_modules(holoso.synthesize(_pow_runtime_exponent, _GENERAL_POW, name="k")) == {
        "cmp",
        "exp2",
        "from_int",
        "log2",
        "mul",
        "mul_ilog2",
        "rint",
    }
    _oracle(_pow_runtime_base_static_exponent, [{"x": 2.0}, {"x": -1.5}])
    _oracle(_pow_runtime_base_negative_exponent, [{"x": 2.0}, {"x": -1.5}])
    _oracle(_pow_runtime_int_base, [{"n": 3}, {"n": -4}])
    _oracle(_pow_runtime_exponent, [{"x": 2.0, "n": 3}, {"x": 0.5, "n": -2}])


# ---------------------------------------------------------------------- operators and their function spellings

type _Comparisons = tuple[bool, bool, bool, bool, bool, bool]
type _Ints = tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int]
type _Floats = tuple[float, float, float, float, float, float, float]
type _Bools = tuple[bool, bool, bool, bool, bool, bool, bool, bool, bool, bool]

_WIDE_ROW = np.full(64, 0.5)

_OPERATORS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fcmp=lean.fcmp(),
        ffromint=lean.ffromint(),
    ),
    wint_min=32,
    wmultiplier=18,
)


def _spelled_ints(a: int, b: int) -> _Comparisons:
    return (
        bool(np.less(a, b)),
        bool(np.less_equal(a, b)),
        bool(np.greater(a, b)),
        bool(np.greater_equal(a, b)),
        bool(np.equal(a, b)),
        bool(np.not_equal(a, b)),
    )


def _spelled_floats(a: float, b: float) -> _Comparisons:
    return (
        bool(np.less(a, b)),
        bool(np.less_equal(a, b)),
        bool(np.greater(a, b)),
        bool(np.greater_equal(a, b)),
        bool(np.equal(a, b)),
        bool(np.not_equal(a, b)),
    )


def _spelled_mixed(a: int, b: float) -> _Comparisons:
    return (
        bool(np.less(a, b)),
        bool(np.less_equal(a, b)),
        bool(np.greater(a, b)),
        bool(np.greater_equal(a, b)),
        bool(np.equal(a, b)),
        bool(np.not_equal(a, b)),
    )


def _operator_ints(a: int, b: int) -> _Comparisons:
    return bool(a < b), bool(a <= b), bool(a > b), bool(a >= b), bool(a == b), bool(a != b)


def _operator_mixed(a: int, b: float) -> _Comparisons:
    return bool(a < b), bool(a <= b), bool(a > b), bool(a >= b), bool(a == b), bool(a != b)


def _library_mixed(a: int, b: float) -> _Comparisons:
    return (
        bool(operator.lt(a, b)),
        bool(operator.le(a, b)),
        bool(operator.gt(a, b)),
        bool(operator.ge(a, b)),
        bool(operator.eq(a, b)),
        bool(operator.ne(a, b)),
    )


def _spelled_int_arithmetic(a: int, b: int) -> _Ints:
    return (
        int(np.add(a, b)),
        int(np.subtract(a, b)),
        int(np.multiply(a, b)),
        int(np.floor_divide(a, b)),
        int(np.remainder(a, b)),
        int(np.left_shift(a, 2)),
        int(np.right_shift(a, 1)),
        int(np.bitwise_and(a, b)),
        int(np.bitwise_or(a, b)),
        int(np.bitwise_xor(a, b)),
        int(np.negative(a)),
        int(np.positive(a)),
        int(np.invert(a)),
        int(np.square(a)),
    )


def _operator_int_arithmetic(a: int, b: int) -> _Ints:
    return (
        int(a + b),
        int(a - b),
        int(a * b),
        int(a // b),
        int(a % b),
        int(a << 2),
        int(a >> 1),
        int(a & b),
        int(a | b),
        int(a ^ b),
        int(-a),
        int(+a),
        int(~a),
        int(a * a),
    )


def _library_int_arithmetic(a: int, b: int) -> _Ints:
    return (
        int(operator.add(a, b)),
        int(operator.sub(a, b)),
        int(operator.mul(a, b)),
        int(operator.floordiv(a, b)),
        int(operator.mod(a, b)),
        int(operator.lshift(a, 2)),
        int(operator.rshift(a, 1)),
        int(operator.and_(a, b)),
        int(operator.or_(a, b)),
        int(operator.xor(a, b)),
        int(operator.neg(a)),
        int(operator.pos(a)),
        int(operator.invert(a)),
        int(operator.mul(a, a)),
    )


def _spelled_float_arithmetic(a: int, b: float) -> _Floats:
    return (
        float(np.add(a, b)),
        float(np.subtract(a, b)),
        float(np.subtract(b, a)),
        float(np.multiply(a, b)),
        float(np.divide(a, b)),
        float(np.negative(b)),
        float(np.square(b)),
    )


def _operator_float_arithmetic(a: int, b: float) -> _Floats:
    return float(a + b), float(a - b), float(b - a), float(a * b), float(a / b), float(-b), float(b * b)


def _spelled_logic(p: bool, q: bool) -> _Bools:
    return (
        bool(np.logical_and(p, q)),
        bool(np.logical_or(p, q)),
        bool(np.logical_xor(p, q)),
        bool(np.logical_not(p)),
        bool(np.equal(p, q)),
        bool(np.not_equal(p, q)),
        bool(np.bitwise_and(p, q)),
        bool(np.bitwise_or(p, q)),
        bool(np.bitwise_xor(p, q)),
        bool(operator.not_(p)),
    )


def _operator_logic(p: bool, q: bool) -> _Bools:
    return (
        bool(p and q),
        bool(p or q),
        bool(p != q),
        bool(not p),
        bool(p == q),
        bool(p != q),
        bool(p & q),
        bool(p | q),
        bool(p ^ q),
        bool(not p),
    )


def _static_logic(p: bool) -> tuple[bool, bool, bool]:
    return (
        bool(np.logical_and(p, True)),
        bool(np.logical_or(p, False)),
        bool(np.logical_xor(True, np.logical_not(True))),
    )


def _same_family_and_value(got: object, want: bool | int | float) -> bool:
    match want:
        case bool():
            return isinstance(got, bool) and got == want
        case int():
            return isinstance(got, holoso.IntValue) and int(got) == want
        case float():
            return isinstance(got, holoso.FloatValue) and float(got) == want


def test_every_operator_spelling_answers_what_the_host_answers() -> None:
    # Mixed pairs stay exactly representable in the float format: numpy and the hardware both promote the integer.
    # The integer pair a unit apart past the format's precision is told apart only by a comparison kept integral.
    bool_pairs = [(False, False), (False, True), (True, False), (True, True)]
    cases: list[tuple[Callable[..., tuple[bool | int | float, ...]], Sequence[tuple[bool | int | float, ...]]]] = [
        (_spelled_ints, [(3, 5), (5, 3), (-4, -4), (-7, 2), (2**22 + 1, 2**22), (2**22, 2**22 + 1)]),
        (
            _spelled_floats,
            [(1.5, 2.5), (2.5, 1.5), (-0.75, -0.75), (0.0, -0.0), (-math.inf, 3.0), (math.inf, math.inf)],
        ),
        (_spelled_mixed, [(3, 3.0), (3, 3.5), (-2, -2.5), (0, -0.0), (7, math.inf), (-7, -math.inf)]),
        (_library_mixed, [(3, 3.0), (-2, -2.5)]),
        (_spelled_int_arithmetic, [(-7, 2), (13, 5), (6, -4), (0, 3)]),
        (_library_int_arithmetic, [(-7, 2), (13, 5)]),
        (_spelled_float_arithmetic, [(3, 1.5), (-2, 0.25), (5, -4.0)]),
        (_spelled_logic, bool_pairs),
        (_static_logic, [(False,), (True,)]),
    ]
    for kernel, rows in cases:
        sim = holoso.synthesize(kernel, _OPERATORS, name="k").numerical_model.elaborate()
        for row in rows:
            for got, want in zip(sim.run(*row), kernel(*row), strict=True):
                assert _same_family_and_value(got, want), (kernel.__name__, row, got, want)


def _many_array_subtractions(v: Float64[np.ndarray, "64"]) -> Float64[np.ndarray, "64"]:
    r = v
    for _ in range(800):
        r = r - _WIDE_ROW
    return r


def test_an_operator_lowered_through_a_library_stub_spends_no_budget() -> None:
    """
    The float difference is a composite (HIR has no float subtraction), and an operator's own lowering is not a
    structure the program asked for, so it must cost the expansion budget nothing. Hence the size: one charge per
    leaf fits the limit, a second (for the stub each leaf inlines) would not.
    """
    evaluator = HirEvaluator(lower(_many_array_subtractions, DEFAULT_UNROLL_MAX_TRIPS).hir)
    assert evaluator.run(*[float(i) for i in range(64)]) == [i - 400.0 for i in range(64)]


def test_every_operator_spelling_is_its_operator() -> None:
    assert _body(_spelled_ints) == _body(_operator_ints)
    assert _body(_spelled_mixed) == _body(_operator_mixed) == _body(_library_mixed)
    assert _body(_spelled_int_arithmetic) == _body(_operator_int_arithmetic) == _body(_library_int_arithmetic)
    assert _body(_spelled_float_arithmetic) == _body(_operator_float_arithmetic)
    assert _body(_spelled_logic) == _body(_operator_logic)


# ---------------------------------------------------------------------- user-function inlining


def _helper(a: float, b: float = 2.0, *, gain: float = 3.0) -> float:
    return (a + b) * gain


def _uses_helper(x: float) -> float:
    return _helper(x) + _helper(x, 1.5) + _helper(x, gain=0.5) + _helper(b=x, a=1.0)


def test_user_inlining_binds_positional_keyword_and_default_arguments() -> None:
    _oracle(_uses_helper, [{"x": 1.0}, {"x": -0.5}, {"x": 2.25}])


def _inner(u: float) -> float:
    return math.sqrt(u * u + 1.0)


def _outer(u: float, v: float) -> float:
    return _inner(u) * _inner(v)


def _uses_nested(x: float) -> float:
    return _outer(x, 2.0 * x)


def test_nested_user_inlining() -> None:
    _oracle(_uses_nested, [{"x": 0.5}, {"x": -3.0}])


def _make_closure_kernel() -> Callable[[float], float]:
    def helper(z: float) -> float:
        return z * 2.0 + 1.0

    def kernel(x: float) -> float:
        return helper(x) - helper(-x)

    return kernel


def test_a_callee_reached_through_a_closure_cell_inlines() -> None:
    _oracle(_make_closure_kernel(), [{"x": 1.25}, {"x": -0.5}])


def _pair(x: float) -> tuple[float, float]:
    return x + 1.0, x - 1.0


def _returns_helper_tuple(x: float) -> tuple[float, float]:
    return _pair(x * 2.0)


def test_a_tuple_returning_helper_feeds_the_kernel_return() -> None:
    _oracle(_returns_helper_tuple, [{"x": 1.0}, {"x": -2.5}])


def _exotic_default(a: float, junk: object = math) -> float:
    return a * 2.0


def _uses_exotic_default(x: float) -> float:
    return _exotic_default(x)


def test_an_unused_non_scalar_default_is_admitted_lazily() -> None:
    _oracle(_uses_exotic_default, [{"x": 3.0}])


def _nan_sentinel(a: float, marker: object = math.nan) -> float:
    return a * 2.0


def _uses_nan_sentinel(x: float) -> float:
    return _nan_sentinel(x)


def test_a_nan_default_is_judged_at_use_not_at_binding() -> None:
    _oracle(_uses_nan_sentinel, [{"x": 1.5}, {"x": -0.25}])


class _MathBase:
    @staticmethod
    def scale(v: float) -> float:
        return v * 3.0


class _MathKit(_MathBase):
    @staticmethod
    def shift(v: float) -> float:
        return v + 1.0

    def plain(v: float) -> float:  # type: ignore[misc]  # deliberately not a method: accessed via the class
        return v * 0.5


def _uses_class_functions(x: float) -> float:
    return _MathKit.scale(x) + _MathKit.shift(x) + _MathKit.plain(x)


def test_staticmethods_and_plain_functions_resolve_through_class_metadata() -> None:
    _oracle(_uses_class_functions, [{"x": 2.0}, {"x": -1.0}])


def _broken_helper(*xs: float) -> float:
    return 0.0


def _dead_arm_call(x: float) -> float:
    if _NEVER:
        return _broken_helper(x)
    return x


def test_a_callee_in_a_statically_dead_arm_is_never_desugared() -> None:
    _oracle(_dead_arm_call, [{"x": 1.5}])


# ---------------------------------------------------------------------- registry-bound array methods


def _method_transpose(x: float) -> float:
    m = np.asarray(((x, 1.0), (2.0, 3.0), (4.0, 5.0)))
    t = m.transpose()
    return float(t[0][1] + t[1][2] + t.shape[0] - t.shape[1])


def _method_ravel(x: float) -> float:
    m = np.asarray(((x, 1.0), (2.0, 3.0)))
    return float(m.ravel()[1] + np.ravel(m)[2] + m.flatten()[3])


def _method_dot(x: float) -> float:
    v = np.asarray((x, 2.0))
    return float(v.dot(np.asarray((3.0, 4.0))))


def _method_trace(x: float) -> float:
    m = np.asarray(((x, 1.0), (2.0, 3.0)))
    return float(m.trace())


def _explicit_descriptor_spelling(x: float) -> float:
    v = np.asarray((x, 2.0, 3.0))
    return float(np.ndarray.flatten(v)[2])


def _sum_method(v: Float64[np.ndarray, "3"], first: bool) -> Callable[[], float]:
    if first:
        return v.sum
    return v.sum


def _method_returned_by_both_branches(x: float, first: bool) -> float:
    return float(_sum_method(np.asarray((x, 1.0, 2.0)), first)())


def test_registry_bound_array_methods() -> None:
    _oracle(_method_transpose, [{"x": 7.0}, {"x": -1.5}])
    _oracle(_method_returned_by_both_branches, [{"x": 7.0, "first": True}, {"x": -1.5, "first": False}])
    _oracle(_method_ravel, [{"x": 7.0}, {"x": 0.5}])
    _oracle(_method_dot, [{"x": 2.0}, {"x": -3.0}])
    _oracle(_method_trace, [{"x": 1.0}, {"x": 4.5}])
    _oracle(_explicit_descriptor_spelling, [{"x": 9.0}])


def _flatten_copies(x: float) -> float:
    m = np.array([[x, 1.0], [2.0, 3.0]])
    flat = m.flatten()
    flat[0] = flat[0] + 9.0  # numpy answers a copy, so neither store reaches `m`
    other = np.ndarray.flatten(m)
    other[3] = x
    return float(flat[0] + other[3] + m[0, 0] + m[1, 1])


def _transposes(m: Float64[np.ndarray, "2 3"]) -> tuple[float, float, float]:
    return float(np.matrix_transpose(m)[2, 0]), float(np.linalg.matrix_transpose(m)[1, 1]), float(m.mT[0, 1])


def test_every_spelling_of_a_matrix_transpose_reads_the_transpose() -> None:
    _oracle(_transposes, [{f"m_{i}_{j}": float(3 * i + j + 1) for i in range(2) for j in range(3)}])


def test_flatten_answers_a_copy() -> None:
    _oracle(_flatten_copies, [{"x": 7.0}, {"x": -0.5}])


def _int_trace_stays_exact() -> bool:
    m = np.asarray(((9007199254740993, 0), (0, 0)))
    return bool(m.trace() == 9007199254740992)


def test_an_integer_trace_keeps_exact_integers() -> None:
    # Fully static, so the word never holds the unholdable operand; a float-domain fold would flip the answer.
    result = holoso.synthesize(_int_trace_stays_exact, _INT_ONLY, name="k")
    assert result.numerical_model.elaborate().run() == [_int_trace_stays_exact()]


def _decorated_by_a_wrapper(x: float) -> float:
    return x * 3.0


_WITHOUT_NUMBA = """
import sys
if sys.argv[1] == "blocked":
    sys.modules["numba"] = None  # an import of numba now fails as if it were not installed
sys.path.insert(0, "examples")
import holoso
from iir1_lpf import IIR1LPF
from tests._modelref import default_options
options = default_options(holoso.FloatFormat(6, 18))
model = holoso.synthesize(IIR1LPF(ALPHA=0.5), options).numerical_model.elaborate()
assert float(model.run(2.0)[0]) == IIR1LPF(ALPHA=0.5)(2.0)
assert "numba.core.registry" not in sys.modules
"""


@pytest.mark.parametrize("numba_state", ["blocked", "unimported"])
def test_a_kernel_builds_without_numba(numba_state: str) -> None:
    # The compiler looks a dispatcher's class up only among the modules already loaded, so it neither needs numba nor
    # imports it: a build works where numba cannot be imported, and leaves it unimported where it could be. A callable
    # instance is asked whether it is a dispatcher, where a plain function is not.
    subprocess.run(
        [sys.executable, "-c", _WITHOUT_NUMBA, numba_state],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
    )


def test_a_jit_dispatcher_is_the_function_it_wraps() -> None:
    # The dispatcher resolves to the function it accelerates, as a callee and as the target -- the shape a
    # SymPy-style code generator produces where numba is installed.
    numba = importlib.import_module("numba")

    jitted = numba.jit(_decorated_by_a_wrapper)

    class Holder:
        def __init__(self) -> None:
            self.helper = jitted
            self.acc = 0.0

        def step(self, x: float) -> float:
            self.acc = self.helper(self.acc + x)
            return self.acc

    assert jitted(1.0) == _decorated_by_a_wrapper(1.0)  # specialize it: a compiled dispatcher is still unwrapped
    sim = holoso.synthesize(Holder().step, _FADD_FMUL, name="jit_callee").numerical_model.elaborate()
    reference = Holder()
    # The dispatcher hangs off the receiver, so its own object graph must not be walked as state.
    assert [port.name for port in sim.outputs] == ["state_acc"]
    for x in (1.0, -2.0, 0.5):
        assert float(sim.run(x)[0]) == reference.step(x), x

    target = holoso.synthesize(jitted, _FADD_FMUL, name="jit_target").numerical_model.elaborate()
    assert float(target.run(3.0)[0]) == 9.0


def _jitted_method_impl(self: object, x: float) -> float:
    self.acc = self.acc + x * 3.0  # type: ignore[attr-defined]
    return self.acc  # type: ignore[attr-defined,no-any-return]


def test_a_class_held_dispatcher_is_the_method_it_wraps() -> None:
    # A dispatcher is a descriptor, so a jitted method reads back as a bound method whose __func__ is it. That
    # must resolve as the target and as a callee, and the state-write scan must see the body it holds.
    numba = importlib.import_module("numba")

    class Filter:
        bump = numba.njit(_jitted_method_impl)

        def __init__(self) -> None:
            self.acc = 0.0

        def step(self, x: float) -> float:
            return self.bump(x)  # type: ignore[no-any-return]

    for name, target in (("jit_method", Filter().bump), ("jit_class_method", Filter().step)):
        sim = holoso.synthesize(target, _FADD_FMUL, name=name).numerical_model.elaborate()
        reference = Filter()
        for x in (1.0, 2.0, -0.5):
            assert float(sim.run(x)[0]) == _jitted_method_impl(reference, x), (name, x)


def _idles(x: float) -> None: ...


def _calls_an_idle_hook(x: float) -> float:
    _idles(x)
    if x > 1.0:
        ...
    else:
        x = x * 3.0
    return x


def test_a_literal_statement_does_nothing() -> None:
    _oracle(_calls_an_idle_hook, [{"x": 0.5}, {"x": 2.0}])


def test_a_fast_math_dispatcher_is_the_function_it_wraps() -> None:
    # Fast math declares no type of its own, so the dispatcher converts nothing.
    numba = importlib.import_module("numba")

    relaxed = numba.njit(fastmath=True)(_decorated_by_a_wrapper)
    sim = holoso.synthesize(relaxed, _FADD_FMUL, name="fastmath").numerical_model.elaborate()
    assert float(sim.run(1.75)[0]) == _decorated_by_a_wrapper(1.75)


class _RaisingAttrs:
    """A dict-backed helper whose absent attributes raise the container's own error."""

    def __getattr__(self, name: str) -> object:
        raise KeyError(name)


class _HoldsRaisingAttrs:
    def __init__(self) -> None:
        self.cfg = _RaisingAttrs()
        self.acc = 0.0

    def step(self, x: float) -> float:
        self.acc = self.acc + x
        return self.acc


def test_state_discovery_does_not_probe_receiver_attributes_for_absent_names() -> None:
    # The wrapper probe deciding what is a component reads the TYPE: probing an absent attribute would run the
    # object's own __getattr__, host code the compiler must not run.
    sim = holoso.synthesize(_HoldsRaisingAttrs().step, _FADD_FMUL, name="raising_attrs").numerical_model.elaborate()
    assert [port.name for port in sim.outputs] == ["state_acc"]
    assert float(sim.run(2.0)[0]) == 2.0


def _scalar_ravel(x: float, n: int) -> tuple[float, int, int]:
    wrapped = np.ravel(x)
    wrapped[0] = wrapped[0] * 2.0  # a fresh one-element array: a scalar has no storage for it to share
    return float(wrapped[0]), int(np.ravel(n)[0]), len(wrapped) + wrapped.ndim


def _nullary_hypot(x: float) -> tuple[float, bool]:
    none = ()
    return x + math.hypot(), math.hypot(*none) == 0.0


def test_the_library_answers_a_scalar_where_numpy_does() -> None:
    _oracle(_scalar_ravel, [{"x": 3.0, "n": -4}, {"x": -2.5, "n": 7}])
    _oracle(_nullary_hypot, [{"x": 3.0}, {"x": -2.5}])
    assert "fhypot" not in _residual_text(_nullary_hypot)


# ---------------------------------------------------------------------- annotations an inlined helper leaves unchecked


def _pair_sum(vs: list[float]) -> float:
    return vs[0] + vs[1]


def _ratio(vs: list[float]) -> float:
    return vs[0] / vs[1]


def _make_list(x: float) -> list[float]:
    return [x, 2.0 * x, 3.0]


def _mutates_a_list(vs: list[float], x: float) -> float:
    vs[0] = x
    return vs[0]


def _declares_a_list_and_returns_nothing(x: float) -> list[float]:  # type: ignore[empty-body]
    pass


def _list_annotated_helpers(x: float, y: float) -> float:
    made = _make_list(x)
    _declares_a_list_and_returns_nothing(x)
    # Unlike a tuple annotation, an unchecked one converts nothing: the int elements divide as ints do.
    return _pair_sum([x, y]) + _pair_sum((1.0, y)) + made[1] * y + _ratio([7, 2])  # type: ignore[arg-type]


def _list_annotated_helper_given_an_array(x: float, y: float) -> float:
    return _mutates_a_list(np.array([x, y]), 3.0) + y  # type: ignore[arg-type]


def test_a_list_annotation_on_an_inlined_helper_is_unchecked_like_any_unrecognized_one() -> None:
    rows: list[_Row] = [{"x": 2.0, "y": -1.5}, {"x": 0.5, "y": 4.0}]
    _oracle(_list_annotated_helpers, rows)
    _oracle(_list_annotated_helper_given_an_array, rows)


# ---------------------------------------------------------------------- a function is the code it holds


def _adds_one(fn: Callable[[float], float]) -> Callable[[float], float]:
    @functools.wraps(fn)
    def wrapper(x: float) -> float:
        return fn(x) + 1.0

    return wrapper


@_adds_one
def _doubled_then_incremented(x: float) -> float:
    return x * 2.0


def _adds_an_operand(fn: Callable[[float], float]) -> Callable[[float, float], float]:
    @functools.wraps(fn)
    def wrapper(a: float, b: float) -> float:
        return fn(a) + b

    return wrapper


@_adds_an_operand
def _wrapped_under_other_parameters(x: float) -> float:
    return x * 2.0


def _calls_wrappers(x: float) -> float:
    return _doubled_then_incremented(x) + _wrapped_under_other_parameters(x, 3.0)


def _forwards_from_elsewhere(fn: Callable[[float], float]) -> Callable[[float], float]:
    # A wrapper of a module that spells `_Sample` as int; `functools.wraps` copies the wrapped function's
    # annotations, which are still those of the module that wrote them.
    def wrapper(x):  # type: ignore[no-untyped-def]
        return fn(x)

    moved = types.FunctionType(wrapper.__code__, {"_Sample": int}, "wrapper", None, wrapper.__closure__)
    return functools.update_wrapper(moved, fn)


_Sample = float


@_forwards_from_elsewhere
def _tripled_sample(x: "_Sample") -> "_Sample":
    return x * 3.0


def test_a_quoted_annotation_resolves_in_the_module_that_wrote_it() -> None:
    sim = holoso.synthesize(_tripled_sample, _FMUL, name="k").numerical_model.elaborate()
    assert float(sim.run(0.75)[0]) == _tripled_sample(0.75)


def _republished(x: float) -> float:
    return x * 4.0


_republished.__name__ = _republished.__qualname__ = "published"


def test_a_wrapper_compiles_as_the_wrapper_it_is() -> None:
    # `functools.wraps` copies the wrapped function's name and annotations and links it as `__wrapped__`; the body
    # that runs is still the wrapper's own, as the compile root and as a callee binding the wrapper's own parameters.
    vectors = [{"x": 1.5}, {"x": -2.0}]
    _oracle(_doubled_then_incremented, vectors)
    _oracle(_calls_wrappers, vectors)


def test_a_function_is_found_by_its_code_whatever_it_is_named() -> None:
    _oracle(_republished, [{"x": 1.5}, {"x": -2.0}])
