"""
The partial-evaluator scalar core, driven black-box through the differential oracle wherever the behavior is
observable (kernels defined here, lowered through `holoso._eel` and compared against CPython), with residual
pins on the location-stripped public `frontend_ir[-1]` where the behavior is invisible to the oracle
(static-control folding, orphan dropping).
"""

import dataclasses
import math
import types
from collections.abc import Callable, Mapping, Sequence

import numpy as np

import holoso
from holoso import OperatorOptions, Options
from holoso._eel import lower

from ._modelref import DEFAULT_UNROLL_MAX_TRIPS, instantiated_modules

from ._eeloracle import assert_hir_matches_reference
from ._public import strip_locations
from . import _options as lean

type _Row = Mapping[str, float | bool | int]

_INT_ONLY = Options(operator=OperatorOptions(), wmultiplier=18)
_FADD = Options(operator=OperatorOptions(fadd=lean.fadd()), wmultiplier=18)
_FMUL = Options(operator=OperatorOptions(fmul=lean.fmul()), wmultiplier=18)
_FCMP = Options(operator=OperatorOptions(fcmp=lean.fcmp()), wmultiplier=18)
_FMUL_ILOG2 = Options(operator=OperatorOptions(fmul_ilog2=lean.fmul_ilog2()), wmultiplier=18)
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

_NEVER = False
_ENABLED = True
_SCALE = 4
_GAIN = 2.5
_BIG_INT = 2**54 + 1
_HUGE_INT = 10**400
_NP_GAIN = np.float64(1.5)
_BOX = types.SimpleNamespace(value=0.0)
_XS = (1.0, 2.0)


def _oracle(fn: Callable[..., object], vectors: Sequence[_Row]) -> None:
    compared = assert_hir_matches_reference(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, fn, vectors, label=fn.__name__)
    assert compared == len(vectors)


def _residual(fn: Callable[..., object], options: Options) -> str:
    return strip_locations(holoso.synthesize(fn, options, name="k").frontend_ir[-1])


def _has_residual_if(text: str) -> bool:
    return any(line.lstrip().startswith("if ") for line in text.splitlines())


# ---------------------------------------------------------------------- arithmetic, promotion, casts


def _mixed(a: float, n: int) -> float:
    return (a - n) * _SCALE + n / 2 - a / n + float(n) * a


def test_mixed_arithmetic_and_promotion() -> None:
    _oracle(_mixed, [{"a": 1.5, "n": 2}, {"a": -0.25, "n": 7}, {"a": 3.0, "n": -3}, {"a": 0.5, "n": 1}])


def _compare_mix(n: int, x: float) -> tuple[bool, bool, bool]:
    return n < x, x <= n, n == 2


def test_mixed_comparisons_promote() -> None:
    _oracle(_compare_mix, [{"n": 2, "x": 2.5}, {"n": 3, "x": 3.0}, {"n": -1, "x": -1.5}, {"n": 2, "x": 1.0}])


def _big_promotion(x: float) -> float:
    return x * _BIG_INT


def test_static_int_meets_float_as_its_image() -> None:
    _oracle(_big_promotion, [{"x": 1.0}, {"x": -0.5}, {"x": 3.25}])


def _int_return_promotes(n: int) -> float:
    return n


def test_declared_float_accepts_int_lane() -> None:
    _oracle(_int_return_promotes, [{"n": 3}, {"n": -17}, {"n": 0}])
    # The host returns the int itself, so only the public model can show that the declared float lane converts it.
    options = Options(operator=OperatorOptions(ffromint=lean.ffromint()), wmultiplier=18)
    result = holoso.synthesize(_int_return_promotes, options, name="k")
    assert [(port.name, port.scalar_type) for port in result.output_ports] == [
        ("out_0", holoso.FloatType(options.ffmt))
    ]
    model = result.numerical_model.elaborate()
    for n in (3, -17, 0):
        (out,) = model.run(n)
        assert isinstance(out, holoso.FloatValue) and float(out) == float(n), n


def _gate_with_static(x: float) -> bool:
    return _ENABLED and x > 0.0


def test_gate_with_static_operand_stays_residual() -> None:
    _oracle(_gate_with_static, [{"x": 1.0}, {"x": -1.0}, {"x": 0.0}])
    assert "band(True," in _residual(_gate_with_static, _FCMP)


# ---------------------------------------------------------------------- control, joins, definite assignment


def _ternary_promotes(c: bool, x: float) -> float:
    return 1 if c else x


def test_join_promotes_static_int_arm() -> None:
    _oracle(_ternary_promotes, [{"c": True, "x": 5.0}, {"c": False, "x": 5.0}, {"c": False, "x": -2.5}])


def _augmented(x: float, n: int) -> tuple[float, int]:
    y = x
    y += 2.5
    y *= x
    m = n
    m //= 2
    m <<= 1
    return y, m


def test_augmented_assignment_rebinds() -> None:
    _oracle(_augmented, [{"x": 1.5, "n": 9}, {"x": -0.5, "n": -9}])


def _static_taken(x: float) -> float:
    if _ENABLED:
        return x * 2.0
    return x / 0.0


def test_static_condition_folds_the_branch_away() -> None:
    _oracle(_static_taken, [{"x": 1.5}, {"x": -2.0}])
    assert not _has_residual_if(_residual(_static_taken, _FMUL_ILOG2))


def _dead_arm_is_lazy(x: float) -> float:
    if _NEVER:
        bad = NEVER_DEFINED + True  # type: ignore[name-defined]  # noqa: F821
        return bad  # type: ignore[no-any-return]
    return x + 1.0


def test_dead_arm_semantics_are_never_judged() -> None:
    """
    The split: the desugar whitelist judges syntax even in dead arms, while the partial evaluator's
    semantics (name resolution, typing) run only where evaluation reaches -- exactly CPython's laziness.
    """
    _oracle(_dead_arm_is_lazy, [{"x": 1.0}, {"x": -1.0}])


def _equal_static_arms(c: bool) -> float:
    return 1 if c else 1.0


def test_equal_arms_join_statically_and_drop_the_branch() -> None:
    _oracle(_equal_static_arms, [{"c": True}, {"c": False}])
    assert not _has_residual_if(_residual(_equal_static_arms, _INT_ONLY))


def _rebind_across_branch(c: bool, x: float) -> float:
    y = x * 2.0
    if c:
        y = y + 1.0
    return y


def test_prior_binding_joins_with_branch_arm() -> None:
    _oracle(_rebind_across_branch, [{"c": True, "x": 1.0}, {"c": False, "x": 1.0}])


def _early_return(x: float) -> float:
    if x > 0.0:
        return x
    return -x


def test_an_early_return_joins_at_the_exit() -> None:
    _oracle(_early_return, [{"x": 3.0}, {"x": -2.0}, {"x": 0.0}])


# ---------------------------------------------------------------------- powers and the budget


def _pow_chains(x: float) -> tuple[float, float, float, float]:
    return x**3, x**1, x**-2, (-2.0) ** 3 * x


def test_power_chains_and_reciprocal() -> None:
    _oracle(_pow_chains, [{"x": 1.5}, {"x": -2.0}, {"x": 0.25}])


def _pow_zero_orphans(a: float, b: float) -> float:
    return (a * b) ** 0


def test_zero_power_orphans_its_base() -> None:
    _oracle(_pow_zero_orphans, [{"a": 2.0, "b": 3.0}])
    text = _residual(_pow_zero_orphans, _INT_ONLY)
    assert "fmul" not in text
    assert "return 1.0" in text


def _exp2_float(note: float) -> float:
    return 2 ** ((note - 69.0) / 12.0)


def _exp2_int_exponent(n: int) -> float:
    return 2.0**n


def test_exponentials_of_two() -> None:
    _oracle(_exp2_float, [{"note": 69.0}, {"note": 57.0}, {"note": 81.5}])
    _oracle(_exp2_int_exponent, [{"n": 0}, {"n": 5}, {"n": -3}])


def _static_pow_folds(x: float) -> float:
    return 7**30 * x + 2**-3


def test_fully_static_powers_fold() -> None:
    _oracle(_static_pow_folds, [{"x": 1.0}, {"x": 1e-20}])


def _pow_residual_exponent(a: float, b: float) -> float:
    return a**b  # type: ignore[no-any-return]


def _pow_float_exponent(x: float) -> float:
    return x**0.5  # type: ignore[no-any-return]


def _pow_int_base_runtime_exponent(n: int) -> float:
    return 2**n  # type: ignore[no-any-return]


def _pow_int_pair(b: int, n: int) -> float:
    return b**n  # type: ignore[no-any-return]


def _pow_negative_base_high_exponent(x: float) -> float:
    return x**7.0  # type: ignore[no-any-return]


def _zero_base_pow(e: float) -> float:
    return 0.0**e  # type: ignore[no-any-return]


def test_residual_powers_lower_through_the_pow_stub() -> None:
    """Runtime exponents C-promote and inline the registry pow_ stub, ints and negative bases included."""
    _oracle(
        _pow_residual_exponent,
        [{"a": 3.0, "b": 2.5}, {"a": 2.0, "b": 2.0}, {"a": 0.5, "b": -1.5}, {"a": -1.0, "b": math.inf}],
    )
    _oracle(_pow_float_exponent, [{"x": 4.0}, {"x": 2.0}, {"x": 0.25}])
    _oracle(_pow_int_base_runtime_exponent, [{"n": 0}, {"n": 5}, {"n": -3}])
    _oracle(
        _pow_int_pair, [{"b": 3, "n": 2}, {"b": 2, "n": 5}, {"b": -2, "n": 3}, {"b": -3, "n": 7}, {"b": 2, "n": -2}]
    )
    _oracle(_pow_negative_base_high_exponent, [{"x": -2.0}, {"x": -1.5}, {"x": 3.0}])
    _oracle(_pow_float_exponent, [{"x": 0.0}])
    _oracle(_zero_base_pow, [{"e": 2.5}, {"e": 0.5}])
    # The degenerate base answers from comparisons alone, without the exp2/log2 pair of the general power.
    assert instantiated_modules(holoso.synthesize(_zero_base_pow, _GENERAL_POW, name="k")) == {"cmp"}


def _overflowing_static_power(x: float) -> float:
    return x + 1e300**3


def test_a_static_power_the_host_refuses_saturates_like_the_datapath() -> None:
    """
    The lowering owns the answer at every binding time: a fold runs the very stub the hardware runs, so an
    overflow saturates to inf as `exp2` already does.
    """
    model = holoso.synthesize(_overflowing_static_power, _FADD, name="k").numerical_model.elaborate()
    assert [float(v) for v in model.run(1.0)] == [math.inf]


_PAST_THE_CHAIN = 200.0  # the bound is 128, so these straddle it
_WITHIN_THE_CHAIN = 100.0


def _exponent_past_the_chain(x: float) -> float:
    return x**_PAST_THE_CHAIN  # type: ignore[no-any-return]


def _int_exponent_past_the_chain(x: float) -> float:
    return x**200


def _exponent_within_the_chain(x: float) -> float:
    return x**_WITHIN_THE_CHAIN  # type: ignore[no-any-return]


def test_a_whole_exponent_past_the_bound_takes_the_general_rung() -> None:
    # The chain spends a trip per exponent bit, so past the bound the exp2/log2 rung takes over, needing hardware
    # the chain does not. Selection gets there without putting an unbounded int through binary64 to judge it.
    assert instantiated_modules(holoso.synthesize(_exponent_within_the_chain, _GENERAL_POW, name="k")) == {"mul"}
    for kernel in (_exponent_past_the_chain, _int_exponent_past_the_chain):  # either spelling of the same value
        modules = instantiated_modules(holoso.synthesize(kernel, _GENERAL_POW, name="k"))
        assert modules == {"cmp", "exp2", "log2", "mul"}, kernel.__name__


def _int_power_past_the_chain(k: int) -> int:
    return k**129 + (3**129) % 17


def test_an_integer_power_past_the_chain_bound_stays_integral() -> None:
    # The bound exists only to hand a float power to the general rung; an integral result has no such rung. Only a
    # base past one tells the 129th power from any other odd one, so the word holds 2**129 well inside its rails.
    options = dataclasses.replace(_INT_ONLY, wint_min=140)
    model = holoso.synthesize(_int_power_past_the_chain, options, name="k").numerical_model.elaborate()
    for k in (-2, -1, 0, 1, 2):
        (out,) = model.run(k)
        assert isinstance(out, holoso.IntValue) and int(out) == _int_power_past_the_chain(k), k


def _dead_pole(x: float) -> float:
    y = 0.0**-1  # noqa: F841
    return x


def test_a_dead_static_pole_is_not_convicted() -> None:
    """An unused pole is no diagnostic: only a survivor is judged."""
    result = holoso.synthesize(_dead_pole, _INT_ONLY, name="k")
    assert "fdiv" not in strip_locations(result.frontend_ir[-1])
    model = result.numerical_model.elaborate()
    assert [[float(v) for v in model.run(x)] for x in (1.5, -2.0)] == [[1.5], [-2.0]]


def _nonnegative_int_fold_stays_int(x: float) -> float:
    return float((3**35) % 10) * x


def _negative_base_fold_stays_int(x: float) -> float:
    return float(((-3) ** 35) % 10) * x


def test_the_exact_fold_is_the_sign_blind_one_python_gives() -> None:
    """The base's sign plays no part: only a negative EXPONENT leaves the integers, as in CPython."""
    _oracle(_nonnegative_int_fold_stays_int, [{"x": 2.0}])
    _oracle(_negative_base_fold_stays_int, [{"x": 2.0}])


# ---------------------------------------------------------------------- environment snapshots


def _global_scalar(x: float) -> float:
    return x * _GAIN + _SCALE


def _quoted_annotations(x: "float") -> "float":
    # The quotes are the fixture: a kernel may still spell its annotations as strings, which the front end resolves
    # with eval_str. Unquoting them here would leave the test unable to fail for the reason it exists.
    return x * 2.0


def test_global_scalars_fold() -> None:
    _oracle(_global_scalar, [{"x": 1.0}, {"x": -2.0}])


def test_quoted_annotations_are_accepted() -> None:
    _oracle(_quoted_annotations, [{"x": 1.5}])


def _make_closure_kernel() -> Callable[[float], float]:
    gain = 3.5

    def kernel(x: float) -> float:
        return x * gain

    return kernel


def test_closure_cells_snapshot() -> None:
    _oracle(_make_closure_kernel(), [{"x": 1.0}, {"x": -2.0}])


def _numpy_global(x: float) -> float:
    return x * _NP_GAIN


def test_numpy_scalars_snapshot_as_their_exact_values() -> None:
    _oracle(_numpy_global, [{"x": 2.0}, {"x": -0.5}])
    assert "env" not in _residual(_numpy_global, _FMUL)


# ---------------------------------------------------------------------- the module boundary


def _returns_nothing(x: float) -> None:
    y = x * 2.0
    assert y == y


def _returns_bare_none(x: float) -> None:
    y = x * 2.0
    assert y == y
    return None


def test_none_kernels_have_no_outputs() -> None:
    _oracle(_returns_nothing, [{"x": 1.0}])
    _oracle(_returns_bare_none, [{"x": 1.0}])


def _mixed_tuple(n: int, x: float) -> tuple[int, float, bool]:
    return n * 2, x / 2.0, x > n


def test_flat_tuple_return() -> None:
    _oracle(_mixed_tuple, [{"n": 3, "x": 1.5}, {"n": -1, "x": -0.5}])


def _nested_tuple(x: float) -> tuple[tuple[float, float], float]:
    return (x, 2.0 * x), x + 1.0


def test_nested_tuple_returns_flatten_row_major() -> None:
    _oracle(_nested_tuple, [{"x": 1.5}, {"x": -2.0}])


# ---------------------------------------------------------------------- the captured environment


def _attr_gap(x: float) -> float:
    return _BOX.value * x  # type: ignore[no-any-return]


def _index_gap(x: float) -> float:
    return _XS[0] * x


def _unpack_gap(x: float) -> float:
    a, b = x, x
    return a + b


def test_captured_aggregates_and_instance_attributes_fold() -> None:
    for fn in (_attr_gap, _index_gap, _unpack_gap):
        _oracle(fn, [{"x": 2.0}, {"x": -1.5}])


def _select_tuple_ternary(c: bool, x: float) -> tuple[float, float]:
    y = (x, 1.0) if c else (2.0, x)
    return y


def test_same_shape_aggregates_join_leafwise() -> None:
    _oracle(_select_tuple_ternary, [{"c": True, "x": 3.0}, {"c": False, "x": 3.0}])


class _Stateful:
    def __init__(self) -> None:
        self.y = 0.0

    def step(self, x: float) -> float:
        self.y = self.y + x
        return self.y


def test_a_state_writing_bound_method_accumulates_across_transactions() -> None:
    _oracle(_Stateful().step, [{"x": 1.5}, {"x": -0.25}, {"x": 4.0}])


# ---------------------------------------------------------------------- fault residualization and hygiene


def _cancelled_huge_int_promotion(x: float) -> float:
    return x + (x * _HUGE_INT) * 0.0


def test_unrepresentable_promotion_residualizes() -> None:
    """
    float(10**400) overflows: CPython raises at the multiply, while the compiler leaves the conversion in the residual,
    where only a surviving use is judged; fastmath then cancels this one, so it builds.
    """
    result = holoso.synthesize(_cancelled_huge_int_promotion, _INT_ONLY, name="k")
    assert "int_to_float" in result.frontend_ir[-1]
    assert [float(v) for v in result.numerical_model.elaborate().run(1.5)] == [1.5]


# 2**53 + 1 is the first integer a binary64 cannot hold, so any lane that routes it through a float is visible.
_UNHOLDABLE = 9007199254740993


def _abs_of_an_unholdable_int() -> bool:
    return abs(-_UNHOLDABLE) == 9007199254740992


def _round_of_an_unholdable_int() -> bool:
    return round(_UNHOLDABLE) == 9007199254740992


def _floor_of_an_unholdable_int() -> bool:
    return math.floor(_UNHOLDABLE) == 9007199254740992


def _min_of_unholdable_ints() -> int:
    return min(_UNHOLDABLE, 9007199254740992)


def _abs_stays_integer(n: int) -> int:
    return abs(-3) + n


def test_a_static_integer_folds_in_the_integer_domain() -> None:
    """
    Regression: every entry named a float operator, so a static integer was rounded before the fold --
    `abs(-(2**53+1))` compared equal to 2**53 -- and gone before the gate below HIR could refuse it.
    """
    for kernel in (_abs_of_an_unholdable_int, _round_of_an_unholdable_int, _floor_of_an_unholdable_int):
        result = holoso.synthesize(kernel, _INT_ONLY, name="k")
        assert result.numerical_model.elaborate().run() == [kernel()], kernel.__name__
    # The min answers an integer past the default word, so it takes a wider one.
    wide = holoso.synthesize(_min_of_unholdable_ints, dataclasses.replace(_INT_ONLY, wint_min=56), name="k")
    (minimum,) = wide.numerical_model.elaborate().run()
    assert isinstance(minimum, holoso.IntValue) and int(minimum) == _min_of_unholdable_ints()
    # The result keeps the integer TYPE too, so it composes with the integer operators rather than poisoning them.
    _oracle(_abs_stays_integer, [{"n": 4}, {"n": -1}])


def _abs_at_the_int64_boundary() -> int:
    return abs(-(2**63))


def _np_abs_at_the_int64_boundary() -> int:
    return int(np.abs(-(2**63)))


def test_the_integer_abs_is_exact_at_arbitrary_precision() -> None:
    """Both spellings share the one IntAbs entry, where the host has numpy wrapping under int64 and `abs` not."""
    for kernel in (_abs_at_the_int64_boundary, _np_abs_at_the_int64_boundary):
        result = holoso.synthesize(kernel, dataclasses.replace(_INT_ONLY, wint_min=65), name="k")
        (magnitude,) = result.numerical_model.elaborate().run()
        assert isinstance(magnitude, holoso.IntValue) and int(magnitude) == 2**63, kernel.__name__


def _log2_of_an_integer_zero(x: float) -> float:
    return x + math.log2(0)


def _exp2_of_an_integer_overflow(x: float) -> float:
    return x + math.exp2(2000)


def _floor_of_a_runtime_integer(a: int) -> int:
    return math.floor(a)


def _rounding_chain_of_a_runtime_integer(a: int) -> int:
    return (round(a) % 3) + math.trunc(a) + math.ceil(a)


def test_rounding_an_integer_is_the_identity_at_either_binding_time() -> None:
    # Their integer entry is the identity stub, so they lower to nothing and the operand stays an integer.
    assert _residual(_floor_of_a_runtime_integer, _INT_ONLY).splitlines()[-1].strip() == "return a"
    _oracle(_floor_of_a_runtime_integer, [{"a": -7}, {"a": 0}, {"a": 5}])
    _oracle(_rounding_chain_of_a_runtime_integer, [{"a": 7}, {"a": -4}])


def _sign_of_a_static_integer(x: float) -> float:
    return x + float(np.sign(-7) % 3)


def test_an_integer_entry_can_be_a_composite_as_well_as_an_operator() -> None:
    # np.sign's integer entry is a composite where abs above is one operator; both must select the integer domain.
    _oracle(_sign_of_a_static_integer, [{"x": 1.5}, {"x": -0.25}])


def test_a_symbol_with_no_integer_entry_promotes_rather_than_asking_the_host() -> None:
    """
    Regression: a static integer used to fold by CALLING the named callee, and a raise there is not an answer --
    `math.log2(0)` raises where the operator's reference computes -inf. Promotion cannot differ for 0 and 0.0.
    """
    for kernel, want in ((_log2_of_an_integer_zero, -math.inf), (_exp2_of_an_integer_overflow, math.inf)):
        result = holoso.synthesize(kernel, _FADD, name="k")
        assert [float(v) for v in result.numerical_model.elaborate().run(0.0)] == [want], kernel.__name__


def test_is_none_always_folds_statically() -> None:
    """
    `is None` is decided entirely at partial evaluation: a residual runtime scalar is never None, a binding-time
    None (an inlined helper's default) answers by host identity, and `None is None` folds outright -- so the
    residual program carries the settled branch and no comparison hardware.
    """

    def scaled(x: float, gain: object = None) -> float:
        if gain is None:
            return x * 2.0
        return x * gain  # type: ignore[operator]

    def kernel(x: float) -> tuple[float, float, bool, bool]:
        defaulted = scaled(x)
        explicit = scaled(x, 4.0)
        runtime_never_none = x is None
        return defaulted, explicit, runtime_never_none, None is None

    vectors = [{"x": v} for v in (0.0, 1.5, -2.25, 8.0)]
    hir = lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir
    assert assert_hir_matches_reference(hir, kernel, vectors, label="is_none") == len(vectors)
    assert not _has_residual_if(_residual(kernel, _FMUL_ILOG2))


def test_is_not_none_selects_the_configured_arm() -> None:
    def biased(x: float, offset: object = None) -> float:
        if offset is not None:
            return x + offset  # type: ignore[operator]
        return x

    def kernel(x: float) -> tuple[float, float]:
        return biased(x), biased(x, 3.0)

    vectors = [{"x": v} for v in (0.0, -1.0, 2.5)]
    hir = lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir
    assert assert_hir_matches_reference(hir, kernel, vectors, label="is_not_none") == len(vectors)
