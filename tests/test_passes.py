"""
HIR optimization and MIR selection: public synthesize-level behavior (values against CPython or independent
literals, operator-module instantiation presence, the latency branch discriminator) plus the white-box contracts that
have no public spelling, the HIR operators' own constant folds among them.
"""

import dataclasses
import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import holoso
from holoso import (
    FloatFormat,
    FloatType,
    FloatValue,
    OperatorOptions,
    Options,
)
from holoso._eel import lower
from holoso._hir import (
    FloatMax,
    FloatMin,
    FloatRounding,
    Rounding,
    BoolAnd,
    BoolNot,
    BoolOr,
    BoolType,
    FloatAdd,
    FloatConst,
    FloatMul,
    FloatType as HirFloatType,
    Hir,
    HirBuilder,
    InPort,
    Operation,
    Operator,
    optimize,
)
from holoso._hir import FloatComparison, NoNumber
from holoso._hir._evaluate import HirEvaluator
from holoso._util import Relation
from holoso._hir._const import BoolConst
from holoso._hir import Branch, BoolSelect, FloatDiv as HirFloatDiv, Phi, FloatSelect
from holoso._hir import (
    FloatAtan2,
    FloatExp2,
    FloatFma,
    FloatHypot,
    FloatIsFinite,
    FloatIsInf,
    FloatIsNegInf,
    FloatIsPosInf,
    FloatLog2,
    FloatSin,
    FloatSqrt,
    FloatToBool,
)
from holoso._hir import (
    BoolXor,
    FloatToInt,
    IntAbs,
    IntAdd,
    IntBwAnd,
    IntBwNot,
    IntBwOr,
    IntBwXor,
    IntConst,
    IntDivFloor,
    IntMod,
    IntMul,
    IntMulPow2,
    IntNeg,
    IntPopcount,
    IntSelect,
    IntShiftLeft,
    IntShiftRight,
    IntSub,
    IntToFloat,
    IntType,
)
from holoso._mir._refuse import refuse
from holoso._mir import lower as lower_to_mir
from ._importguard import forbidden_imports
from ._public import instance_count
from ._modelref import (
    branch_boundary_kernel,
    mir_options,
    const_branch_kernel,
    DEFAULT_IFCONV_MAX_OPS,
    default_tolerance,
    DEFAULT_UNROLL_MAX_TRIPS,
    diamond_then_loop_kernel,
    instantiated_modules as _instantiated,
    overlap_spill_kernel,
    phi_swap_loop,
    within,
)
from ._examples import equal_temperament
from . import _options as lean

FMT = FloatFormat(6, 18)
OPTIONS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fmul_ilog2=lean.fmul_ilog2(),
        fcmp=lean.fcmp(),
    ),
    ffmt=FMT,
    wmultiplier=18,
)
INT_OPTIONS = Options(operator=OperatorOptions(), wmultiplier=18)
OPS = mir_options(OPTIONS)


def _synth(
    target: Callable[..., object], options: Options = OPTIONS, name: str | None = None
) -> holoso.SynthesisResult:
    return holoso.synthesize(target, options, name=name or target.__name__.strip("_"))


def _ints(values: list[FloatValue | holoso.IntValue | bool]) -> list[int | bool]:
    out: list[int | bool] = []
    for value in values:
        assert not isinstance(value, FloatValue)
        out.append(value if isinstance(value, bool) else int(value))
    return out


def test_a_constant_only_kernel_lowers_to_its_exact_value() -> None:
    def f() -> float:
        return 3.5

    result = _synth(f, name="const_only")
    assert _instantiated(result) == set()
    assert float(result.numerical_model.elaborate().run()[0]) == 3.5


def test_a_power_of_two_scale_selects_the_exponent_operator() -> None:
    def quarter(a: float) -> float:
        return a * 0.25

    def doubled(a: float) -> float:
        return 2 * a

    def fourth(a: float) -> float:
        return a / 4.0

    for kernel in (quarter, doubled, fourth):
        result = _synth(kernel)
        assert _instantiated(result) == {"mul_ilog2"}, kernel.__name__
        sim = result.numerical_model.elaborate()
        for a in (1.0, -0.5, 0.0, 6.0):
            assert float(sim.run(a)[0]) == kernel(a), f"{kernel.__name__}({a})"


def test_div_by_nonpow2_const_becomes_reciprocal_multiply() -> None:
    def f(a: float) -> float:
        return a / 3.0

    result = _synth(f, name="div3")
    assert _instantiated(result) == {"mul"}
    sim = result.numerical_model.elaborate()
    for a in (3.0, -1.5, 0.75):
        want = a / 3.0
        assert within(float(sim.run(a)[0]), want, *default_tolerance(FMT, 2, magnitude=max(1.0, abs(want)))), a


_WIDE_OPTIONS = dataclasses.replace(OPTIONS, ffmt=FloatFormat(12, 24))
"""
An exponent field wide enough to hold values the compiler's own binary64 cannot, which is what makes the host-side
declinations below reachable through the public API at all.
"""


def test_a_reciprocal_the_host_cannot_hold_leaves_the_division_standing() -> None:
    # `x/c == x*(1/c)` only where the reciprocal is a number: a subnormal divisor has none the host can hold, so
    # minting it answers infinity for a quotient that is an ordinary, representable value.
    def f(a: float) -> float:
        return a / 1e-320

    result = _synth(f, _WIDE_OPTIONS, name="div_subnormal")
    assert _instantiated(result) == {"divsqrt"}
    got = float(result.numerical_model.elaborate().run(1e-20)[0])
    want = 1e-20 / 1e-320
    assert within(got, want, *default_tolerance(_WIDE_OPTIONS.ffmt, 2, magnitude=want))


def test_adjacent_constant_scalings_compose_into_one() -> None:
    # Associativity is chartered, so a value scaled twice is scaled once -- and costs exactly what the collapsed
    # spelling costs, whether the two scales are ordinary factors, exact exponents, or one of each.
    def factors(a: float) -> float:
        return (a * 3.0) * 5.0

    def one_factor(a: float) -> float:
        return a * 15.0

    def exponents(a: float) -> float:
        return (((a * 2.0) * 4.0) * 8.0) * 16.0

    def one_exponent(a: float) -> float:
        return a * 1024.0

    def mixed(a: float) -> float:
        return (a * 3.0) * 4.0

    def one_mixed(a: float) -> float:
        return a * 12.0

    for composed, collapsed in ((factors, one_factor), (exponents, one_exponent), (mixed, one_mixed)):
        result, reference = _synth(composed), _synth(collapsed)
        assert result.latency == reference.latency, composed.__name__
        assert _instantiated(result) == _instantiated(reference), composed.__name__
        sim = result.numerical_model.elaborate()
        for a in (1.0, -0.5, 0.0, 6.0):
            assert float(sim.run(a)[0]) == collapsed(a), f"{composed.__name__}({a})"


def test_a_composition_landing_on_a_negative_power_of_two_keeps_its_exponent() -> None:
    # The sign is part of a scaling, not part of its constant: a composition landing on a NEGATIVE power of two must
    # stay an exponent plus a free sign sideband, exactly as the pair it replaces was. Materializing it as a constant
    # instead subjects an unbounded exact scale to the format, which refuses whatever the format cannot hold.
    def negated(a: float) -> float:
        return (a * 2.0**40) * -1.0

    def negated_and_doubled(a: float) -> float:
        return (a * 2.0**40) * -2.0

    for kernel in (negated, negated_and_doubled):
        result = _synth(kernel)
        assert _instantiated(result) == {"mul_ilog2"}, kernel.__name__

    # The same fact where the format CAN hold the constant, so nothing refuses and only the selection shows it.
    wide = _synth(negated, dataclasses.replace(OPTIONS, ffmt=FloatFormat(8, 36)), name="negated_wide")
    assert _instantiated(wide) == {"mul_ilog2"}
    sim = wide.numerical_model.elaborate()
    for a in (1.0, -0.5, 0.0, 6.0):
        assert float(sim.run(a)[0]) == -(a * 2.0**40), a

    # And the scaler alone suffices: a kernel needing no general multiplier must not acquire one.
    scaler_only = Options(operator=OperatorOptions(fmul_ilog2=lean.fmul_ilog2()), ffmt=FMT, wmultiplier=18)
    assert _instantiated(_synth(negated, scaler_only, name="negated_scaler_only")) == {"mul_ilog2"}


def test_a_constant_multiplier_the_format_cannot_hold_is_carried_apart() -> None:
    # A constant the optimizer minted faces the format alone, and the significand of any scaling lies in [1, 2),
    # which every format holds exactly. So a scale that fits no single constant always fits two, and the kernels
    # below build rather than being refused over a number appearing nowhere in their source.
    def composed(a: float) -> float:
        return (a * 2.0**40) * 3.0

    def tiny_constant(a: float) -> float:
        return a * math.cos(math.pi / 2)  # the front end folds this to 6.1e-17, which e6m18 cannot hold

    for kernel, probes in ((composed, (1e-9, 3e-9)), (tiny_constant, (1e9, 4e9))):
        result = _synth(kernel)
        assert _instantiated(result) == {"mul", "mul_ilog2"}, kernel.__name__
        sim = result.numerical_model.elaborate()
        for a in probes:
            want = kernel(a)
            assert within(float(sim.run(a)[0]), want, *default_tolerance(FMT, 2, magnitude=want)), f"{kernel} {a}"


def test_an_ordinary_scaling_pair_is_not_split() -> None:
    # The split is for what one constant cannot carry; a pair that composes to an ordinary constant must still
    # collapse to the single multiply, not acquire a second operation.
    def f(a: float) -> float:
        return (a * 4.0) * 3.0

    def collapsed(a: float) -> float:
        return a * 12.0

    result = _synth(f, name="ordinary_pair")
    assert _instantiated(result) == {"mul"}
    assert result.latency == _synth(collapsed).latency
    assert float(result.numerical_model.elaborate().run(2.0)[0]) == 24.0


def test_a_composed_scaling_declines_where_the_host_arithmetic_rails() -> None:
    # The composition is the associativity identity, whose precondition is that the compiler's OWN arithmetic holds
    # the product -- not that the target format does. A railed product is no product, so the exact exponents stand,
    # where folding them would scale by a materialized infinity instead.
    def f(a: float) -> float:
        return (a * 2.0**1023) * 4.0

    result = _synth(f, name="railed_pair")
    assert _instantiated(result) == {"mul_ilog2"}
    sim = result.numerical_model.elaborate()
    assert [float(sim.run(a)[0]) for a in (0.0, 1.0, -1.0)] == [0.0, math.inf, -math.inf]


def _two_chained_multiplies(a: float, b: float) -> float:
    """A chain no composition can shorten -- the cost reference for a declined one."""
    return (a * 3.0) * b


def test_a_composed_scaling_declines_where_the_host_arithmetic_collapses() -> None:
    # The other side of the same precondition. Both constants survive this format, and so does their true product;
    # only the host loses it, and folding there would answer zero for every input.
    def f(a: float) -> float:
        return (a * 1e-200) * 1e-200

    result = _synth(f, _WIDE_OPTIONS, name="collapsed_pair")
    assert _instantiated(result) == {"mul"}
    assert result.latency == _synth(_two_chained_multiplies, _WIDE_OPTIONS).latency
    got = float(result.numerical_model.elaborate().run(1e100)[0])
    assert within(got, 1e-300, *default_tolerance(FloatFormat(12, 24), 2, magnitude=1e-300))


def test_a_composed_scaling_declines_where_the_product_is_subnormal() -> None:
    # Gradual underflow is a partial collapse, and the guard is about what the compiler's arithmetic can carry, not
    # about whether it returned something: a product landing in the host's subnormals keeps only the bits underflow
    # leaves it, so materializing it would round a constant this format holds exactly.
    def f(a: float) -> float:
        return (a * 1e-200) * 1e-120

    result = _synth(f, _WIDE_OPTIONS, name="subnormal_product")
    assert _instantiated(result) == {"mul"}
    assert result.latency == _synth(_two_chained_multiplies, _WIDE_OPTIONS).latency
    # 1e-320 is a host subnormal carrying ~13 significand bits; folding it lands ~185 ulp off the true product. The
    # operand lifts the answer into the host's normal range, where reading it back keeps every bit the format holds.
    got = float(result.numerical_model.elaborate().run(2.0**200)[0])
    want = math.ldexp(1e-200, 200) * 1e-120
    assert within(got, want, *default_tolerance(_WIDE_OPTIONS.ffmt, 2, magnitude=want))


def test_a_signed_power_of_two_scales_by_its_exponent_however_it_is_spelled() -> None:
    # One value, three spellings, one selection: the sign of an exact power of two rides the free sideband, so
    # nothing here needs a general multiplier and a kernel configured without one still builds.
    def scaled(a: float) -> float:
        return a * -16.0

    def divided(a: float) -> float:
        return a / -8.0

    scaler_only = Options(operator=OperatorOptions(fmul_ilog2=lean.fmul_ilog2()), ffmt=FMT, wmultiplier=18)
    for kernel in (scaled, divided):
        result = _synth(kernel, scaler_only)
        assert _instantiated(result) == {"mul_ilog2"}, kernel.__name__
        sim = result.numerical_model.elaborate()
        for a in (1.0, -2.5, 0.0, 6.0):
            assert float(sim.run(a)[0]) == kernel(a), f"{kernel.__name__}({a})"


def test_the_absorbing_zero_outranks_a_composition() -> None:
    # `x*0 == 0` holds for the non-finite operand too, so the pair must not be combined into the indeterminate form
    # first: composing `inf` with `0.0` names no number and would refuse a build that has a defined answer.
    def f(a: float) -> float:
        return (a * math.inf) * 0.0

    result = _synth(f, name="inf_then_zero")
    assert _instantiated(result) == set()
    assert float(result.numerical_model.elaborate().run(3.0)[0]) == 0.0


def _narrow_options() -> Options:
    return dataclasses.replace(OPTIONS, ffmt=FloatFormat(3, 4))


def test_wide_supported_pow2_uses_ilog2_operator() -> None:
    def f(a: float) -> float:
        return a * 16.0

    result = _synth(f, _narrow_options(), name="x16")
    assert _instantiated(result) == {"mul_ilog2"}
    sim = result.numerical_model.elaborate()
    # FloatFormat(3, 4) tops out at 2**3 * 1.9375 == 15.5, so 16.0 rails to the infinity while -8.0 is exact.
    for value, want in [(1.0, math.inf), (-0.5, -8.0), (0.0, 0.0)]:
        assert float(sim.run(value)[0]) == want, value


def test_a_scale_past_the_float_range_builds_and_rails() -> None:
    """The exponent is an integer constant, so no scale is refused; past the format's range the scaler rails."""

    def f(a: float) -> float:
        return a * 64.0

    result = _synth(f, _narrow_options(), name="x64")
    assert _instantiated(result) == {"mul_ilog2"}
    sim = result.numerical_model.elaborate()
    # 64.0 and -32.0 both lie past FloatFormat(3, 4)'s 15.5 ceiling, so each rails to its signed infinity.
    for value, want in [(1.0, math.inf), (-0.5, -math.inf), (0.0, 0.0)]:
        assert float(sim.run(value)[0]) == want, value


def test_an_exponent_past_the_int_format_clamps_where_the_scaler_rails() -> None:
    """
    A count past the int word lies far beyond the float's dynamic range, so the clamped exponent rails identically.
    """

    def f(a: float) -> tuple[float, float]:
        return a * 2.0**1000, a / 2.0**1000

    options = dataclasses.replace(OPTIONS, ffmt=FloatFormat(4, 5), wint_min=2)
    result = _synth(f, options, name="clamped_scale")
    assert _instantiated(result) == {"mul_ilog2"}
    sim = result.numerical_model.elaborate()
    # Any nonzero value scaled by 2**±1000 leaves FloatFormat(4, 5) entirely: signed infinity up, zero down.
    for value, want in [(1.0, [math.inf, 0.0]), (-1.5, [-math.inf, 0.0]), (0.0, [0.0, 0.0])]:
        assert [float(v) for v in sim.run(value)] == want, value


def test_subtraction_folds_into_second_operand_sign() -> None:
    def f(a: float, b: float) -> float:
        return a - b

    result = _synth(f, name="sub")
    assert _instantiated(result) == {"add"}
    assert instance_count(result.verilog_output.verilog, "fadd") == 1
    sim = result.numerical_model.elaborate()
    for a, b in [(2.0, 0.5), (0.5, 2.0), (-1.0, -3.0)]:
        assert float(sim.run(a, b)[0]) == a - b


def test_operand_negation_folds_into_operator() -> None:
    def f(a: float, b: float) -> float:
        return a * (-b)

    result = _synth(f, name="mulneg")
    assert _instantiated(result) == {"mul"}
    assert instance_count(result.verilog_output.verilog, "fmul") == 1
    sim = result.numerical_model.elaborate()
    for a, b in [(2.0, 0.5), (-4.0, 0.25), (3.0, 0.0)]:
        assert float(sim.run(a, b)[0]) == a * (-b)


def test_pure_sign_output_adds_no_operation() -> None:
    def f(a: float) -> float:
        return -abs(a)

    result = _synth(f, name="negabs")
    assert _instantiated(result) == set()
    sim = result.numerical_model.elaborate()
    for a in (-2.0, 0.0, 1.5):
        assert float(sim.run(a)[0]) == -abs(a)


def test_a_mixed_expression_selects_only_real_operators() -> None:
    def f(a: float, b: float) -> float:
        return (a - b) * 0.25 + a * b

    result = _synth(f, name="mixed_expr")
    assert _instantiated(result) == {"add", "mul", "mul_ilog2"}
    sim = result.numerical_model.elaborate()
    for a, b in [(2.0, 0.5), (1.0, 1.0), (-4.0, 0.25)]:
        assert float(sim.run(a, b)[0]) == f(a, b)


def test_ekf1_stateless_synthesis() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import ekf1_stateless

    result = _synth(ekf1_stateless.update_x_P, name="ekf1_stateless")
    assert len(result.input_ports) == 17
    assert len(result.output_ports) == 9
    # The source's only division, x22 = 1 / x21, takes the divider, and the "2 * ..." terms the exponent scaler.
    assert _instantiated(result) == {"add", "divsqrt", "mul", "mul_ilog2"}


def _deep_cfg_kernel(p0: float) -> float:
    # A doubly-nested unrolled loop (each trip count well under the unroll threshold) with a per-iteration branch.
    # Unrolling chains ~2700 basic blocks, so the CFG reverse-postorder DFS recurses far deeper than Python's default
    # recursion limit. The accumulator stays >=0, so every iteration takes the add arm: the result is the input + 900.
    acc = p0
    for _i in range(30):
        for _j in range(30):
            if acc > 0.0:
                acc = acc + 1.0
            else:
                acc = acc - 1.0
    return acc


def test_deep_cfg_does_not_overflow_recursion() -> None:
    # Regression: the HIR/MIR/LIR reverse-postorder traversals walked the block CFG recursively, so a deep CFG -- here
    # nested unrolled loops chaining thousands of blocks -- overflowed Python's recursion limit with a RecursionError;
    # the iterative DFS compiles cleanly. The whole front-to-back pipeline runs (each layer contains a CFG DFS), and
    # the bit-exact model is checked against the plain-Python reference; the allocation's quality is beside the point.
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fcmp=lean.fcmp()), ffmt=FMT, regalloc_effort=0, wmultiplier=18
    )
    sim = _synth(_deep_cfg_kernel, options, name="deep_cfg").numerical_model.elaborate()
    for x in (0.5, 2.0, 8.0):  # acc stays positive -> +900 every time; 0.5/2.0/8.0 are exact in ZKF
        assert float(sim.run(x)[0]) == _deep_cfg_kernel(x)


def test_absorbing_and_identity_boolean_connectives_reduce() -> None:
    # Regression (user): a partially-constant connective reduces through its absorbing element (`x or True` -> True,
    # `x and False` -> False), and its identity element drops out (`x or False` -> x, `x and True` -> x), which
    # is what collapses the residual `and` a chained comparison leaves once a statically-true link folds.
    builder = HirBuilder()
    builder.block()
    x = builder.input("x", BoolType())  # a dynamic boolean operand
    true_, false_ = builder.bool_const(True), builder.bool_const(False)
    builder.output("or_abs", builder.operation(BoolOr(), [x, true_]))
    builder.output("and_abs", builder.operation(BoolAnd(), [x, false_]))
    builder.output("or_id", builder.operation(BoolOr(), [x, false_]))
    builder.output("and_id", builder.operation(BoolAnd(), [x, true_]))
    builder.ret()
    reduced = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    out = {o.name: reduced.nodes[o.value] for o in reduced.outputs}
    assert out["or_abs"] == BoolConst(True)
    assert out["and_abs"] == BoolConst(False)
    assert isinstance(out["or_id"], InPort) and out["or_id"].name == "x"
    assert isinstance(out["and_id"], InPort) and out["and_id"].name == "x"


def _hir_of(target: object, ifconv_max_ops: int = DEFAULT_IFCONV_MAX_OPS) -> Hir:
    return optimize(lower(target, DEFAULT_UNROLL_MAX_TRIPS).hir, ifconv_max_ops)


# A converted diamond leaves straight-line code whose latency is exact, so latency[1] is a number;
# a surviving real branch makes the latency data-dependent and latency[1] is None.


def test_an_absolute_value_ignores_the_signs_beneath_it() -> None:
    def kernel(x: float, y: float) -> float:
        return abs(-x) - abs(x) + y

    def passthrough(x: float, y: float) -> float:
        return y

    assert _synth(kernel, name="abs_signs").latency == _synth(passthrough, name="passthrough").latency


def test_if_conversion_collapses_a_pure_diamond() -> None:
    def f(a: float, b: float) -> float:
        if a > b:
            y = a + b
        else:
            y = a - b
        return y

    result = _synth(f, name="pure_diamond")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for a, b in [(2.0, 0.5), (0.5, 2.0), (1.0, 1.0)]:
        assert float(sim.run(a, b)[0]) == f(a, b)


def test_if_conversion_refuses_an_unspeculatable_arm() -> None:
    # Division must not be speculated: a div-by-zero on the not-taken path would assert the module error flag.
    def f(a: float, b: float) -> float:
        if a > b:
            y = a + b
        else:
            y = a / b
        return y

    result = _synth(f, name="unspec_arm")
    assert result.latency[1] is None  # the diamond survives as a real branch
    assert "divsqrt" in _instantiated(result)
    sim = result.numerical_model.elaborate()
    for a, b in [(3.0, 1.0), (1.0, 2.0), (1.0, 4.0)]:
        assert float(sim.run(a, b)[0]) == f(a, b)


def test_if_conversion_speculates_a_hypotenuse() -> None:
    # Unlike the division above, a hypotenuse cannot fault on a never-taken path: the atan2 lowering raises nothing
    # and the expansion's only error-bearing primitive is a root over a sum of squares.
    def f(a: float, b: float) -> float:
        if a > b:
            y = a + b
        else:
            y = math.hypot(a, b)
        return y

    options = dataclasses.replace(
        OPTIONS,
        operator=dataclasses.replace(OPTIONS.operator, filog2=lean.filog2()),
    )
    result = _synth(f, options, name="spec_hypot")
    assert result.latency[1] is not None  # the diamond collapsed rather than surviving as a branch
    sim = result.numerical_model.elaborate()
    for a, b in [(3.0, 1.0), (3.0, 4.0), (5.0, 12.0)]:  # exact in the format on both arms
        assert float(sim.run(a, b)[0]) == f(a, b)


def test_if_conversion_respects_the_arm_size_budget() -> None:
    def f(a: float, b: float) -> float:
        if a > b:
            y = (a + b) * a + b  # three operations, one over the budget below
        else:
            y = a - b  # a negate and an add: exactly at the budget, so only the then-arm can refuse
        return y

    over = _synth(f, dataclasses.replace(OPTIONS, ifconv_max_ops=2), name="budget_over")
    within_budget = _synth(f, dataclasses.replace(OPTIONS, ifconv_max_ops=3), name="budget_within")
    assert over.latency[1] is None
    assert within_budget.latency[1] is not None
    for result in (over, within_budget):
        sim = result.numerical_model.elaborate()
        for a, b in [(2.0, 0.5), (0.5, 2.0), (1.0, 1.0)]:
            assert float(sim.run(a, b)[0]) == f(a, b)


def test_zero_budget_still_converts_the_operation_free_diamond() -> None:
    def constant_arms(a: float, b: float) -> float:
        if a > b:
            y = 1.0
        else:
            y = 2.0
        return y

    def one_op_arm(a: float, b: float) -> float:
        if a > b:
            y = a + b
        else:
            y = 1.0
        return y

    zero_budget = dataclasses.replace(OPTIONS, ifconv_max_ops=0)
    converted = _synth(constant_arms, zero_budget, name="const_arms")
    refused = _synth(one_op_arm, zero_budget, name="one_op_arm")
    assert converted.latency[1] is not None
    assert refused.latency[1] is None
    for result, kernel in ((converted, constant_arms), (refused, one_op_arm)):
        sim = result.numerical_model.elaborate()
        for a, b in [(2.0, 0.5), (0.5, 2.0), (1.0, 1.0)]:
            assert float(sim.run(a, b)[0]) == kernel(a, b)


def test_ifconv_budget_changes_the_schedule_but_never_the_result() -> None:
    # The knob's whole contract. The latency check is what keeps it honest: without it the comparison would still
    # pass if the budget stopped having any effect at all.
    def f(a: float, b: float, c: float) -> float:
        if a > b:
            y = a + b
        else:
            y = a * c
        if y > c:
            z = y + 1.0
        else:
            z = y - c
        return z

    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul(), fcmp=lean.fcmp()), ffmt=FMT, wmultiplier=18
    )
    branchy = holoso.synthesize(f, dataclasses.replace(options, ifconv_max_ops=0), name="ifconv_branchy")
    converted = holoso.synthesize(f, dataclasses.replace(options, ifconv_max_ops=64), name="ifconv_converted")
    assert branchy.latency[1] is None, "a zero budget must leave the diamonds as branches"
    assert converted.latency[0] == converted.latency[1], "the budget no longer converts the diamonds"
    left, right = branchy.numerical_model.elaborate(), converted.numerical_model.elaborate()
    for a, b, c in [(1.0, 0.5, 2.0), (0.5, 1.0, -2.0), (-3.0, -4.0, 0.25), (0.0, 0.0, 1.0), (2.0, 2.0, -1.0)]:
        want = f(a, b, c)  # exact at these vectors, so both configurations answer the CPython value
        got_branchy, got_converted = float(left.run(a, b, c)[0]), float(right.run(a, b, c)[0])
        assert got_branchy == want, f"branchy diverged from Python at ({a}, {b}, {c})"
        assert got_converted == want, f"converted diverged from Python at ({a}, {b}, {c})"


def test_if_conversion_converts_a_boolean_phi_merge() -> None:
    # A diamond merging a boolean collapses to straight-line code; both arms are dynamic comparisons.
    def f(a: float, b: float, c: float) -> float:
        if a > b:
            flag = b > c
        else:
            flag = a > c
        return float(flag)

    result = _synth(f, name="bool_phi_merge")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for a, b, c in [(3.0, 2.0, 1.0), (3.0, 2.0, 2.5), (1.0, 2.0, 0.5), (1.0, 2.0, 1.5)]:
        assert float(sim.run(a, b, c)[0]) == f(a, b, c)


def test_if_conversion_converts_an_integer_phi_merge() -> None:
    # The integer dual, so min/max/sign cost one mux rather than a branch.
    def f(a: int, b: int) -> int:
        if a > b:
            y = a + b
        else:
            y = a - b
        return y

    result = _synth(f, INT_OPTIONS, name="int_phi_merge")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for a, b in [(3, 1), (1, 3), (2, 2), (-5, -9)]:
        assert _ints(sim.run(a, b)) == [f(a, b)]


def test_an_error_bearing_integer_arm_stays_behind_its_guard() -> None:
    # Floor-division and modulo assert the div-by-zero flag, so a never-taken arm holding one must not be speculated.
    def f(a: int, b: int) -> int:
        if a > b:
            y = a + b
        else:
            y = a // b
        return y

    result = _synth(f, INT_OPTIONS, name="int_guarded_div")
    assert result.latency[1] is None
    assert "idivs" in _instantiated(result)
    sim = result.numerical_model.elaborate()
    for a, b in [(3, 1), (1, 3), (-7, 2)]:
        assert _ints(sim.run(a, b)) == [f(a, b)]


def test_if_conversion_reduces_constant_armed_boolean_select() -> None:
    # The state-machine merge shape: arms are boolean constants, so the merge reduces to plain gates and the whole
    # kernel stays straight-line -- exactly the schmitt/pfd collapse.
    def f(a: float, b: float, hold: bool) -> float:
        if a > b:
            flag = True
        else:
            flag = hold  # passthrough arm
        return float(flag)

    result = _synth(f, name="const_armed_select")
    assert result.latency[1] is not None
    hir = _hir_of(f)  # the collapse itself is invisible publicly (inline selects produce no branch): white-box
    assert len(hir.blocks) == 1
    assert not any(
        isinstance(n, Operation) and isinstance(n.operator, (BoolSelect, FloatSelect)) for n in hir.nodes.values()
    ), "the constant-armed bselect must reduce to gates, not survive as a mux"
    sim = result.numerical_model.elaborate()
    for a, b in [(2.0, 1.0), (1.0, 2.0)]:
        for hold in (False, True):
            assert float(sim.run(a, b, hold)[0]) == f(a, b, hold)


def test_bselect_reductions_are_truth_table_correct() -> None:
    # The bool-mux strength-reduction identities (a bselect with constant arms collapses to and/or/not/passthrough)
    # must be bit-exact. Every shape runs over the full boolean input cube against its CPython reference; a wrong
    # identity -- e.g. (c,False,True) reduced to c not ~c -- mismatches here.
    def shapes(c: bool, t: bool, f: bool) -> tuple[bool, bool, bool, bool, bool, bool, bool, bool]:
        if c:  # (c, True, False) -> c
            y0 = True
        else:
            y0 = False
        if c:  # (c, False, True) -> not c
            y1 = False
        else:
            y1 = True
        if c:  # (c, True, f) -> c or f
            y2 = True
        else:
            y2 = f
        if c:  # (c, False, f) -> (not c) and f
            y3 = False
        else:
            y3 = f
        if c:  # (c, t, True) -> (not c) or t
            y4 = t
        else:
            y4 = True
        if c:  # (c, t, False) -> c and t
            y5 = t
        else:
            y5 = False
        if c:  # (c, t, f) -> bselect kept
            y6 = t
        else:
            y6 = f
        if c:  # (c, t, ~f) -> kept, the inversion riding the arm conditioner
            y7 = t
        else:
            y7 = not f
        return y0, y1, y2, y3, y4, y5, y6, y7

    result = _synth(shapes, name="bselect_shapes")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for combo in itertools.product([False, True], repeat=3):
        assert list(sim.run(*combo)) == list(shapes(*combo)), combo


def test_identical_mux_arms_collapse_whatever_the_selector() -> None:
    # `mux(c, X, X) == X` is the universal mux identity the constant-arm reductions depend on. The shape appears
    # only once if-conversion interns both arms into one block, so each arm's comparison becomes a self-comparison;
    # the mux must be gone from the graph (white-box: inline selects are publicly invisible), and the kernels must
    # answer exactly as CPython does.
    def identical_bool_arms(x: float) -> bool:
        doubled = x * 2.0
        if x > 0.0:
            same = (x * 2.0) == doubled
        else:
            same = (x * 2.0) == doubled
        return same

    def identical_float_arms(x: float) -> float:
        doubled = x * 2.0
        if x > 0.0:
            picked = x * 2.0
        else:
            picked = doubled
        return picked

    for kernel, read in ((identical_bool_arms, bool), (identical_float_arms, float)):
        hir = _hir_of(kernel)
        assert not any(
            isinstance(n, Operation) and isinstance(n.operator, (BoolSelect, FloatSelect)) for n in hir.nodes.values()
        ), f"{kernel.__name__}: a mux over identical arms survived"
        result = _synth(kernel)
        assert result.latency[1] is not None, kernel.__name__
        sim = result.numerical_model.elaborate()
        for x in (-8.0, -1.0, 0.0, 0.5, 3.0):
            got, want = read(sim.run(x)[0]), read(kernel(x))
            assert got == want, f"{kernel.__name__}({x}): got {got}, want {want}"


def test_if_conversion_collapses_nested_chains_to_one_block() -> None:
    def f(x: float, y: float) -> float:
        if x > 0.0:
            a = x + y
        else:
            a = x - y
        if y > 0.0:
            b = a * 2.0
        else:
            b = a * 4.0
        return b

    result = _synth(f, name="nested_chain")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for x, y in [(1.0, 2.0), (-1.0, 2.0), (1.0, -2.0), (-1.5, -0.5)]:
        assert float(sim.run(x, y)[0]) == f(x, y)


def _returns_under_two_tests(a: float, b: float) -> float:
    if a > 0.0:
        if b > 0.0:
            return a + b
    return a - b


def _returns_under_one_conjunction(a: float, b: float) -> float:
    if a > 0.0 and b > 0.0:
        return a + b
    return a - b


def _returns_under_two_failing_tests(a: float, b: float) -> float:
    if a <= 0.0:
        pass
    else:
        if b <= 0.0:
            pass
        else:
            return a + b
    return a - b


@pytest.mark.parametrize(
    "nested, flat",
    [
        (_returns_under_two_tests, _returns_under_one_conjunction),
        (_returns_under_two_failing_tests, _returns_under_one_conjunction),
    ],
)
def test_nested_ifs_cost_what_one_compound_test_does(
    nested: Callable[[float, float], float], flat: Callable[[float, float], float]
) -> None:
    def kernel(a: float, b: float) -> float:
        return nested(a, b) * 2.0

    def reference(a: float, b: float) -> float:
        return flat(a, b) * 2.0

    result = _synth(kernel, name="nested_ifs")
    assert result.latency == _synth(reference, name="compound_test").latency
    sim = result.numerical_model.elaborate()
    for a, b in itertools.product((-1.5, 0.5, 1.5, 4.0), repeat=2):
        assert float(sim.run(a, b)[0]) == kernel(a, b), (a, b)


def test_nested_ifs_failing_with_different_values_meet_in_a_select() -> None:
    def helper(a: float, b: float) -> float:
        r = a
        if a > 0.0:
            r = a * 2.0
            if b > r:
                return r + b
        return r - b

    def kernel(a: float, b: float) -> float:
        return helper(a, b) * 2.0

    result = _synth(kernel, name="nested_ifs_select")
    assert result.latency[1] is not None
    sim = result.numerical_model.elaborate()
    for a, b in itertools.product((-1.5, 0.5, 1.5, 4.0), repeat=2):
        assert float(sim.run(a, b)[0]) == kernel(a, b), (a, b)


def test_a_chain_of_folded_tests_stays_within_the_budget() -> None:
    # Each break's test folds into the one before it, which the first trip's break then computes too, until the test
    # they make together is as large as the budget allows: a longer chain leaves the shortest path where it was.
    def breaks_within(trips: int) -> Callable[[float], float]:
        def kernel(x: float) -> float:
            for _ in range(trips):
                if x < 0.5:
                    break
                x = x - 1.0
            return x

        return kernel

    shortest = [_synth(breaks_within(trips), name=f"breaks_{trips}").latency[0] for trips in (16, 32)]
    assert shortest[0] == shortest[1]


def test_a_fold_leaves_a_merge_with_one_predecessor_for_pruning() -> None:
    # The first fold leaves the shared block with one predecessor and a phi, which must not be folded next as an inner
    # test, losing the phi. Built directly: the front end leaves no branch into a block with several predecessors.
    builder = HirBuilder()
    entry, test, shared, high, low, end = (builder.block() for _ in range(6))
    builder.position_at(entry)
    a, b = builder.input("a", HirFloatType()), builder.input("b", HirFloatType())
    zero, one, two = builder.float_const(0.0), builder.float_const(1.0), builder.float_const(2.0)
    builder.branch(builder.operation(FloatComparison(Relation.GT), [a, zero]), test, shared)
    builder.position_at(test)
    builder.branch(builder.operation(FloatComparison(Relation.GT), [b, zero]), low, shared)
    builder.position_at(shared)
    v = builder.phi(HirFloatType(), [(entry, a), (test, b)])
    builder.branch(builder.operation(FloatComparison(Relation.GT), [v, one]), high, low)
    builder.position_at(high)
    doubled = builder.operation(FloatMul(), [v, two])
    builder.jump(end)
    builder.position_at(low)
    g = builder.phi(HirFloatType(), [(test, a), (shared, v)])
    incremented = builder.operation(FloatAdd(), [g, one])
    builder.jump(end)
    builder.position_at(end)
    builder.output("out_0", builder.phi(HirFloatType(), [(high, doubled), (low, incremented)]))
    builder.ret()

    def reference(a: float, b: float) -> float:
        if a > 0.0 and b > 0.0:
            return a + 1.0
        v = b if a > 0.0 else a
        return v * 2.0 if v > 1.0 else v + 1.0

    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    for a_, b_ in [(1.0, 2.0), (1.0, -1.0), (2.0, -1.0), (-1.0, 5.0), (-3.0, 0.0), (0.5, 0.5), (1.0, 3.0)]:
        assert HirEvaluator(hir).run(a_, b_) == [reference(a_, b_)], (a_, b_)


def test_nested_ifs_do_not_speculate_an_inner_division() -> None:
    # A division hoisted out of the inner test would run, and could raise the error output, on the path the outer test
    # rejects. That error is not visible to the numerical model, and the branch survives on the quotient below either
    # way, so the public latency is blind too: white-box.
    def f(a: float, b: float) -> float:
        if b > 0.0:
            if a / b > 1.0:
                return a / (b - 1.0)
        return b

    hir = _hir_of(f)
    entry = next(block for block in hir.blocks if block.id == hir.entry)
    operators = [node.operator for vid in entry.operations if isinstance(node := hir.nodes[vid], Operation)]
    assert not any(isinstance(operator, HirFloatDiv) for operator in operators)


def test_if_conversion_repoints_loop_header_phi_arms() -> None:
    # A diamond inside a while body: the dissolved merge block fed the loop-header phis, whose arms must repoint to
    # the spliced block (the localized pin for the repoint path; the examples exercise it only end-to-end). The outer
    # runtime loop keeps the public latency data-dependent either way, so the discriminator is blind here: white-box.
    def f(x: float) -> float:
        w = x
        while w > 0.0:
            if w > 2.0:
                step = 2.0
            else:
                step = 1.0
            w = w - step
        return w

    hir = _hir_of(f)
    selects = [n for n in hir.nodes.values() if isinstance(n, Operation) and isinstance(n.operator, FloatSelect)]
    assert len(selects) == 1
    block_ids = {b.id for b in hir.blocks}
    for node in hir.nodes.values():
        if isinstance(node, Phi):
            assert all(pred in block_ids for pred, _ in node.arms), "phi arms must reference surviving blocks only"


def test_dead_diamond_frees_its_condition_cone() -> None:
    # Conversion turns control dependence into data dependence: when a diamond's merged results are entirely unused,
    # its condition cone becomes ordinary dead code -- INCLUDING an error-bearing division feeding only the
    # condition, which then reports nothing (exactly as an unused division without a branch around it reports
    # nothing). This pins the documented semantics of the error sideband: executed operators only.
    def f(a: float, b: float, x: float) -> float:
        if bool(a / b):
            y = x + 1.0
        else:
            y = x - 1.0
        _ = y  # the merged result is never returned: the whole diamond, condition cone included, is dead
        return x

    result = _synth(f, name="dead_diamond")
    assert result.latency[1] is not None
    assert _instantiated(result) == set(), "the unused condition cone (division included) is dead code"
    sim = result.numerical_model.elaborate()
    for a, b, x in [(1.0, 0.0, 2.5), (0.0, 1.0, -3.0)]:  # the dead division never runs, so b == 0 is inert
        assert float(sim.run(a, b, x)[0]) == x


def test_the_operator_families_are_leaves_over_one_shared_vocabulary() -> None:
    """
    The families answer only to `_common`: were one to import another, the shared vocabulary would have to live in
    whichever family happened to be lowest, which is how a family module becomes everyone's dumping ground.
    """
    families = ["holoso._operators._float", "holoso._operators._int", "holoso._operators._bool"]
    for family in families:
        for other in families:
            if family != other:
                assert not forbidden_imports(family, other), f"{family} reaches into {other}"
        assert not forbidden_imports("holoso._operators._common", family), f"the shared vocabulary reaches {family}"


def test_a_reduction_minted_constant_does_not_reach_the_datapath() -> None:
    # A reduction can mint what another rule would erase: the one-shot latch below reduces to `first and False`,
    # which is the constant False written the long way. Every connective a reduction mints therefore passes through
    # the declared algebra in the same walk, or the latch live-out ships as a live boolean operation.
    class Primed:
        def __init__(self) -> None:
            self.y: float = 0.0
            self._first: bool = True

        def __call__(self, x: float) -> float:
            if self._first:
                self._first = False
                self.y = x
            else:
                self.y = self.y + 0.5 * (x - self.y)
            return self.y

    hir = _hir_of(Primed().__call__)
    first = next(slot for slot in hir.state_slots if slot.name == "_first")
    assert hir.nodes[first.live_out] == BoolConst(False)


def test_integer_identity_and_absorbing_operands_simplify_against_a_runtime_value() -> None:
    # The declared integer identities and absorbing elements simplify against an operand the folder cannot see.
    # Only the arithmetic links (`+ 0`, `* 1`, `* 0`) would instantiate modules, so the empty set pins their
    # folds; the bitwise links are inline either way, and their reductions are pinned white-box on the graph.
    def f(n: int) -> tuple[int, int, int, int]:
        return ((((n + 0) * 1) | 0) ^ 0) & -1, n * 0, n | -1, n & 0

    result = _synth(f, INT_OPTIONS, name="int_identities")
    assert _instantiated(result) == set()
    sim = result.numerical_model.elaborate()
    for n in (-9, -1, 0, 1, 7, 1000):
        assert _ints(sim.run(n)) == list(f(n))


def test_a_constant_integer_expression_folds_away_entirely() -> None:
    # Folding is exact at arbitrary precision -- no width, no saturation -- so a fully static integer expression
    # disappears before MIR ever has to hold it in a machine word, and no converter or multiplier is instantiated.
    def f() -> float:
        k = 2 + 3
        return float(k * 2**24)  # past the machine word, within the float

    result = _synth(f, name="const_int_fold")
    assert _instantiated(result) == set()
    assert float(result.numerical_model.elaborate().run()[0]) == float(5 * 2**24)


def test_integer_folding_is_exact_across_the_vocabulary() -> None:
    huge = 3**500  # far past any hardware width, and past the binary64 carrier
    cases: list[tuple[Operator, list[int], int]] = [
        (IntAdd(), [huge, 1], huge + 1),
        (IntSub(), [1, huge], 1 - huge),
        (IntMul(), [huge, -huge], -(huge**2)),
        (IntDivFloor(), [7, 2], 3),
        (IntDivFloor(), [-7, 2], -4),
        (IntDivFloor(), [7, -2], -4),
        (IntDivFloor(), [-7, -2], 3),
        (IntMod(), [7, 2], 1),
        (IntMod(), [-7, 2], 1),
        (IntMod(), [7, -2], -1),
        (IntMod(), [-7, -2], -1),
        (IntShiftLeft(), [huge, 64], huge << 64),
        (IntShiftRight(), [-huge, 64], -huge >> 64),
        (IntBwAnd(), [0b1100, 0b1010], 0b1000),
        (IntBwOr(), [0b1100, 0b1010], 0b1110),
        (IntBwXor(), [0b1100, 0b1010], 0b0110),
        (IntNeg(), [huge], -huge),
        (IntMulPow2(64), [huge], huge << 64),
        (IntAbs(), [-huge], huge),
        (IntPopcount(), [-huge], huge.bit_count()),
        (IntBwNot(), [huge], ~huge),
    ]
    for operator, operands, expected in cases:
        builder = HirBuilder()
        builder.block()
        builder.output("y", builder.operation(operator, [builder.int_const(operand) for operand in operands]))
        builder.ret()
        hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
        assert not [node for node in hir.nodes.values() if isinstance(node, Operation)], operator
        assert hir.nodes[hir.outputs[0].value] == IntConst(expected), operator


def test_integer_folding_has_no_size_limit() -> None:
    # A big shift is computed, not declined: an expression the user wrote is one the user asked for, and folding it
    # is exactly what the same program does in Python. Nothing about the compiler's convenience stops a fold, so an
    # all-constant integer expression always disappears -- no machine word ever has to hold it.
    builder = HirBuilder()
    builder.block()
    shifted = builder.operation(IntShiftLeft(), [builder.int_const(1), builder.int_const(20_000)])
    builder.output(
        "y", builder.operation(IntToFloat(), [builder.operation(IntBwAnd(), [shifted, builder.int_const(0)])])
    )
    builder.ret()

    raw = builder.finish()
    hir = optimize(raw, DEFAULT_IFCONV_MAX_OPS)
    assert not [node for node in hir.nodes.values() if isinstance(node, Operation)]
    assert hir.nodes[hir.outputs[0].value] == FloatConst(0.0)
    lower_to_mir(raw, OPS)  # nothing integer survives


def test_the_integer_subtraction_rules_the_shared_algebra_cannot_state() -> None:
    # `x - 0` is `x` while `0 - x` is the negation, so each direction is its own rule; the negation is the
    # only direction that needs a subtraction. Pooling hides op counts, so the artifact pins one instance of the
    # adder and no other module class.
    def f(n: int) -> tuple[int, int, int]:
        return n - 0, 0 - n, n - n

    result = _synth(f, INT_OPTIONS, name="int_sub_rules")
    assert _instantiated(result) == {"iadds"}
    assert instance_count(result.verilog_output.verilog, "iadds") == 1
    sim = result.numerical_model.elaborate()
    for n in (-9, -1, 0, 1, 7, 1000):
        assert _ints(sim.run(n)) == list(f(n))


def test_a_power_of_two_integer_product_is_built_as_a_multiplication() -> None:
    # The exponent is absorbed into the scaling operator from either side; the machine builds that as an ordinary
    # multiplication, because a product rails where a left shift would drop what leaves the word.
    def f(n: int) -> tuple[int, int]:
        return n * 8, 4 * n

    result = _synth(f, INT_OPTIONS, name="int_pow2_product")
    assert _instantiated(result) == {"imuls"}
    sim = result.numerical_model.elaborate()
    for n in (-9, -1, 0, 1, 7, 1000):
        assert _ints(sim.run(n)) == [n * 8, 4 * n]


def test_integer_negations_share_one_tracking_across_their_spellings() -> None:
    # `x * -1` and `x // -1` are negations rather than a product and a quotient, so no multiplier or divider
    # module appears; `-(-x)` returns the base and `n + (-n)` folds to zero, so nothing is added either. The
    # surviving negations bind the one pooled adder.
    def f(n: int) -> tuple[int, int, int, int]:
        return -(-n), n + (-n), n * -1, n // -1

    result = _synth(f, INT_OPTIONS, name="int_negations")
    assert _instantiated(result) == {"iadds"}
    assert instance_count(result.verilog_output.verilog, "iadds") == 1
    sim = result.numerical_model.elaborate()
    for n in (-9, -1, 0, 1, 7, 1000):
        assert _ints(sim.run(n)) == list(f(n))


def test_integer_division_and_remainder_reduce_against_their_constants() -> None:
    # Every quotient and remainder here reduces -- identity, power-of-two shift/mask, self, zero -- so no divider
    # is instantiated; where CPython raises (n == 0), the reductions answer for the operand they erased.
    def f(n: int) -> tuple[int, int, int, int, int, int, int, int, int]:
        return n // 1, n // 8, n // n, 0 // n, n % 1, n % -1, n % 8, n % n, 0 % n

    result = _synth(f, INT_OPTIONS, name="int_divmod_rules")
    assert "idivs" not in _instantiated(result)
    sim = result.numerical_model.elaborate()
    for n in (-9, -1, 1, 7, 1000):
        assert _ints(sim.run(n)) == list(f(n))
    assert _ints(sim.run(0)) == [0, 0, 1, 0, 0, 0, 0, 0, 0]  # q // q == 1 and r % r == 0, whatever q turns out to be


def test_bitwise_value_equality_and_complement_rules() -> None:
    def f(n: int) -> tuple[int, int, int, int, int, int, int, int]:
        return n ^ n, n & n, n | n, n ^ -1, ~(~n), n & ~n, n | ~n, n ^ ~n

    sim = _synth(f, INT_OPTIONS, name="int_bitwise_rules").numerical_model.elaborate()
    for n in (-9, -1, 0, 1, 7, 1000):
        assert _ints(sim.run(n)) == list(f(n))


def test_the_bitwise_reductions_fold_on_the_graph() -> None:
    # The bitwise operators are inline, so no public artifact can witness these folds: white-box over the optimizer.
    builder = HirBuilder()
    builder.block()
    n = builder.input("n", IntType())
    inverted = builder.operation(IntBwNot(), [n])
    builder.output("xor_self", builder.operation(IntBwXor(), [n, n]))
    builder.output("annihilated", builder.operation(IntBwAnd(), [n, inverted]))
    builder.output("saturated", builder.operation(IntBwOr(), [n, inverted]))
    builder.output("disagreed", builder.operation(IntBwXor(), [n, inverted]))
    builder.output("complement", builder.operation(IntBwXor(), [n, builder.int_const(-1)]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    outputs = {out.name: hir.nodes[out.value] for out in hir.outputs}
    assert outputs["xor_self"] == outputs["annihilated"] == IntConst(0)
    assert outputs["saturated"] == outputs["disagreed"] == IntConst(-1)
    assert isinstance(outputs["complement"], Operation) and outputs["complement"].operator == IntBwNot()


def _reflexive_int(n: int) -> tuple[bool, bool, bool, bool, bool, bool]:
    return n == n, n <= n, n >= n, n != n, n < n, n > n


def _reflexive_float(x: float) -> tuple[bool, bool, bool, bool, bool, bool]:
    return x == x, x <= x, x >= x, x != x, x < x, x > x


@pytest.mark.parametrize(
    "target,options,values", [(_reflexive_int, INT_OPTIONS, (-9, 0, 7)), (_reflexive_float, OPTIONS, (-9.5, 0.0, 7.0))]
)
def test_a_reflexive_comparison_folds_to_its_truth(
    target: Callable[..., tuple[bool, ...]], options: Options, values: tuple[int | float, ...]
) -> None:
    # The charter admits no NaN, so every relation is decided over equal operands without seeing their value, and no
    # comparator is instantiated.
    result = _synth(target, options)
    assert _instantiated(result) == set()
    sim = result.numerical_model.elaborate()
    for value in values:
        assert list(sim.run(value)) == list(target(value))


def test_the_boolean_connectives_fold_over_equal_operands() -> None:
    builder = HirBuilder()
    builder.block()
    b = builder.input("b", BoolType())
    builder.output("and_self", builder.operation(BoolAnd(), [b, b]))
    builder.output("or_self", builder.operation(BoolOr(), [b, b]))
    builder.output("xor_self", builder.operation(BoolXor(), [b, b]))
    builder.output("inverted", builder.operation(BoolXor(), [b, builder.bool_const(True)]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    outputs = {out.name: hir.nodes[out.value] for out in hir.outputs}
    assert isinstance(outputs["and_self"], InPort) and isinstance(outputs["or_self"], InPort)
    assert outputs["xor_self"] == BoolConst(False)
    assert isinstance(outputs["inverted"], Operation) and outputs["inverted"].operator == BoolNot()


def test_the_extrema_of_one_value_are_that_value() -> None:
    builder = HirBuilder()
    builder.block()
    x = builder.input("x", HirFloatType())
    builder.output("min_self", builder.operation(FloatMin(), [x, x]))
    builder.output("max_self", builder.operation(FloatMax(), [x, x]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    assert [out.value for out in hir.outputs] == [x, x]


def test_an_integer_self_division_erases_an_operand_that_names_no_number() -> None:
    # The integer dual of the float rule below: `5 // 0` has no value for the fold, so it is an operand the
    # compiler cannot see, and `q // q` and `q % q` speak for it whatever it turns out to be -- the division
    # reduces, its operand goes dead, and nothing is left for the survivor sweep to convict.
    builder = HirBuilder()
    builder.block()
    q = builder.operation(IntDivFloor(), [builder.int_const(5), builder.int_const(0)])
    builder.output("quotient", builder.operation(IntDivFloor(), [q, q]))
    builder.output("remainder", builder.operation(IntMod(), [q, q]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    assert hir.nodes[hir.outputs[0].value] == IntConst(1)
    assert hir.nodes[hir.outputs[1].value] == IntConst(0)
    assert not [node for node in hir.nodes.values() if isinstance(node, Operation)]


@pytest.mark.parametrize(
    "operator, operands, expected",
    [
        (FloatFma(), (2.0, 3.0, 4.0), 10.0),
        (FloatExp2(), (math.inf,), math.inf),
        (FloatExp2(), (-math.inf,), 0.0),
        (FloatExp2(), (1e10,), math.inf),  # past the carrier, upward only
        (FloatLog2(), (math.inf,), math.inf),
        (FloatSqrt(), (math.inf,), math.inf),
        (FloatHypot(2), (math.inf, 1.0), math.inf),
        (FloatHypot(2), (1.5e308, 1.5e308), math.inf),  # math.hypot saturates rather than raising, so the fold does
        (FloatHypot(2), (-math.inf, 1.0), math.inf),  # a magnitude is never negative
        (FloatAtan2(), (math.inf, math.inf), math.pi / 4.0),
        (FloatRounding(Rounding.FLOOR), (2.7,), 2.0),
        (FloatRounding(Rounding.TRUNC), (-2.7,), -2.0),
        (FloatSin(), (0.0,), 0.0),
    ],
)
def test_a_float_fold_takes_the_ideal_result_over_the_extended_domain(
    operator: Operator, operands: tuple[float, ...], expected: float
) -> None:
    # The transcendental and rounding folds take the ideal result over the whole extended domain, infinities included;
    # nothing here consults a numeric format, and overflow becomes the mathematically right infinity.
    hir = _optimized_constant_operation(operator, *operands)
    assert hir.nodes[hir.outputs[0].value] == FloatConst(expected)


def _wrapped_infinity_times_zero(wrapper: Operator) -> Hir:
    builder = HirBuilder()
    builder.block()
    wrapped = builder.operation(wrapper, [builder.float_const(math.inf)])
    builder.output("y", builder.operation(FloatMul(), [wrapped, builder.float_const(0.0)]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    refuse(hir)
    return hir


def test_an_operand_naming_no_number_is_claimed_by_the_absorbing_zero() -> None:
    # `sin(inf)` names NO number, so it is an operand the compiler cannot see, and the absorbing zero claims it exactly
    # as it claims a runtime one. The wrapper is deleted by that rewrite, so nothing naming no number survives -- a
    # refusal missed under the charter's license, never a wrong answer, and the alternative would be an identity that
    # consults how its operand was produced.
    hir = _wrapped_infinity_times_zero(FloatSin())
    assert hir.nodes[hir.outputs[0].value] == FloatConst(0.0)


def test_a_self_division_erases_an_operand_that_names_no_number() -> None:
    # `x/x == 1` speaks for an operand the compiler cannot see, and `inf + -inf` is one: the fold has no value for
    # it. So the quotient reduces and the sum goes with it, leaving nothing for the survivor sweep to convict.
    builder = HirBuilder()
    builder.block()
    settled = builder.operation(FloatAdd(), [builder.float_const(math.inf), builder.float_const(-math.inf)])
    builder.output("y", builder.operation(HirFloatDiv(), [settled, settled]))
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    assert hir.nodes[hir.outputs[0].value] == FloatConst(1.0)
    assert not [node for node in hir.nodes.values() if isinstance(node, Operation)]


@pytest.mark.parametrize(
    "operator, expected",
    [
        (FloatIsFinite(), [True, True, False, False]),
        (FloatIsInf(), [False, False, True, True]),
        (FloatIsPosInf(), [False, False, True, False]),
        (FloatIsNegInf(), [False, False, False, True]),
    ],
    ids=["isfinite", "isinf", "isposinf", "isneginf"],
)
def test_float_classification_folds_at_host_precision(operator: Operator, expected: list[bool]) -> None:
    # Left to MIR these fold AFTER conversion into the target format, so 1e100 classified as non-finite in a narrow
    # build -- a constant whose value depends on the selected hardware, which the charter forbids. Folding in HIR
    # settles them in the compiler's own arithmetic instead.
    for operand, want in zip([0.0, 1e100, math.inf, -math.inf], expected, strict=True):
        hir = _optimized_constant_operation(operator, operand)
        assert hir.nodes[hir.outputs[0].value] == BoolConst(want), (operator, operand)


def test_a_float_to_bool_cast_folds_at_host_precision() -> None:
    # A magnitude the configured format would flush to zero is nonzero to the compiler, and the compiler's answer is
    # the one that stands: the cast folds True.
    hir = _optimized_constant_operation(FloatToBool(), 2.0**-200)
    assert hir.nodes[hir.outputs[0].value] == BoolConst(True)


def test_a_constant_condition_selects_a_mux_arm_in_every_scalar_family() -> None:
    # A mux whose select line never moves is not a mux. The three families are the same identity, so leaving any one
    # of them out would be exactly the special-casing the design forbids.
    builder = HirBuilder()
    builder.block()
    x = builder.input("x", HirFloatType())
    runtime_int = builder.operation(FloatToInt(), [x])
    runtime_bool = builder.operation(FloatToBool(), [x])
    true, false = builder.bool_const(True), builder.bool_const(False)
    builder.output("float", builder.operation(FloatSelect(), [true, builder.float_const(3.0), x]))
    builder.output("bool", builder.operation(BoolSelect(), [false, runtime_bool, builder.bool_const(True)]))
    builder.output(
        "int",
        builder.operation(IntToFloat(), [builder.operation(IntSelect(), [true, builder.int_const(7), runtime_int])]),
    )
    builder.ret()

    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    chosen = {out.name: hir.nodes[out.value] for out in hir.outputs}
    assert chosen["float"] == FloatConst(3.0)
    assert chosen["bool"] == BoolConst(True)
    assert chosen["int"] == FloatConst(7.0)
    assert not [node for node in hir.nodes.values() if isinstance(node, Operation)]


def test_the_float_integer_round_trip_is_a_truncation() -> None:
    # float(int(x)) == trunc(x) for every x, and a rounding over an already-integral value is the identity, so the
    # nest collapses to one truncation and a truncation of a floor collapses to the floor.
    builder = HirBuilder()
    builder.block()
    x = builder.input("x", HirFloatType())
    builder.output("round_trip", builder.operation(IntToFloat(), [builder.operation(FloatToInt(), [x])]))
    builder.output(
        "idempotent",
        builder.operation(FloatRounding(Rounding.TRUNC), [builder.operation(FloatRounding(Rounding.FLOOR), [x])]),
    )
    builder.ret()

    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    operators = [n.operator for n in hir.nodes.values() if isinstance(n, Operation)]
    assert sorted(operators, key=repr) == [FloatRounding(Rounding.FLOOR), FloatRounding(Rounding.TRUNC)]
    assert hir.nodes[hir.outputs[0].value] == Operation(FloatRounding(Rounding.TRUNC), (hir.input_ids[0],))
    assert hir.nodes[hir.outputs[1].value] == Operation(FloatRounding(Rounding.FLOOR), (hir.input_ids[0],))


def _optimized_constant_operation(operator: Operator, *operands: float) -> Hir:
    """`operator(consts...)` wired to an output so DCE keeps it, run through the whole HIR pipeline."""
    builder = HirBuilder()
    builder.block()
    result = builder.operation(operator, [builder.float_const(operand) for operand in operands])
    builder.output("y", result)
    builder.ret()
    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    refuse(hir)  # the boundary's gate judges the optimized graph, as it does on a synthesis
    return hir


@pytest.mark.parametrize(
    "operator, operand, expected",
    [
        (FloatLog2(), 0.0, -math.inf),
        *(
            (FloatRounding(rounding), infinity, infinity)
            for rounding in (Rounding.FLOOR, Rounding.CEIL, Rounding.TRUNC, Rounding.NEAREST_EVEN)
            for infinity in (math.inf, -math.inf)
        ),
        (FloatRounding(Rounding.NEAREST_EVEN), 2.5, 2.0),
        (FloatRounding(Rounding.NEAREST_EVEN), 3.5, 4.0),
    ],
)
def test_a_pole_the_operator_reference_answers_folds_to_that_value(
    operator: Operator, operand: float, expected: float
) -> None:
    # Each evaluate follows its own registered np reference: np.log2 answers the
    # one-sided -inf limit at the pole like the RTL, and an infinity passes through the rounding family.
    # These DO name the value the hardware computes, so the fold hands it back instead of refusing.
    hir = _optimized_constant_operation(operator, operand)
    assert hir.nodes[hir.outputs[0].value] == FloatConst(expected)


def test_folds_are_immune_to_the_ambient_numpy_error_state() -> None:
    # The compiler runs in-process with user code, and np.seterr(all="raise") is a common defensive setting
    # there; a fold must answer the same values regardless and leak neither warnings nor FloatingPointError.
    with np.errstate(all="raise"):
        assert FloatLog2().evaluate([FloatConst(0.0)]) == FloatConst(-math.inf)
        with pytest.raises(NoNumber):
            FloatLog2().evaluate([FloatConst(-1.0)])
        assert FloatExp2().evaluate([FloatConst(1e30)]) == FloatConst(math.inf)


class _NanConfig:
    def __init__(self) -> None:
        self._unused = math.nan
        self._v = 0.0

    def step(self, x: float, /) -> float:
        self._v = self._v + x
        return x


def test_nan_in_untouched_attribute_is_accepted_by_public_synthesis() -> None:
    options = Options(operator=OperatorOptions(fadd=lean.fadd()), ffmt=FloatFormat(8, 23), wmultiplier=18)
    result = holoso.synthesize(_NanConfig().step, options, name="nan_config")
    assert [port.name for port in result.output_ports] == ["out_0"]
    model = result.numerical_model.elaborate()
    assert [float(v) for v in model.run(1.5)] == [1.5]
    assert [float(v) for v in model.run(-2.0)] == [-2.0]


def test_an_arm_a_proven_guard_excludes_is_deleted_rather_than_merely_unconvicted() -> None:
    # The quotient is not spared a conviction, it is not there. A division is unspeculatable, so nothing but pruning
    # can remove it -- and with it the guard, leaving an exact schedule.
    def excluded_by_a_guard(x: float) -> float:
        r = x
        if (x * 0.0) > 1.0:
            r = 1.0 / (x * 0.0)
        return r

    result = _synth(excluded_by_a_guard)
    assert result.latency[1] is not None, "the guard itself survived"
    assert _instantiated(result) == set(), "the excluded arm's quotient survived the pruning that proves its guard"
    sim = result.numerical_model.elaborate()
    for x in (3.0, -1.0, 0.0):
        assert float(sim.run(x)[0]) == x


def test_a_loop_whose_test_is_proven_false_dissolves_entirely() -> None:
    # Only the graph's `x*0 == 0` identity decides this test, so the front end residualizes a real loop.
    def never_enters(x: float) -> float:
        y = x
        while (y * 0.0) > 1.0:
            y = y + 1.0
        return y

    result = _synth(never_enters)
    assert result.latency[1] is not None, "the loop test survived"
    assert _instantiated(result) == set(), "the body's addition survived a loop that is never entered"
    sim = result.numerical_model.elaborate()
    for x in (3.0, -1.0, 0.0):
        assert float(sim.run(x)[0]) == x


def test_pruning_one_guard_settles_the_next() -> None:
    # Why reduction and pruning are a mutual fixpoint and not a sequence: the second guard is undecidable until the
    # first arm is gone, so one pass of each leaves it standing. Both guards must be gone, not merely the first.
    def cascade(x: float) -> float:
        r = 1.0
        if (x * 0.0) > 1.0:
            r = 2.0
        if r > 1.5:
            return 3.0
        return 4.0

    result = _synth(cascade)
    assert result.latency[1] is not None
    assert _instantiated(result) == set(), "an unsettled guard would if-convert into a select over a live comparison"
    sim = result.numerical_model.elaborate()
    for x in (3.0, -1.0, 0.0):
        assert float(sim.run(x)[0]) == cascade(x) == 4.0


def test_a_state_slot_live_out_follows_a_merge_pruning_collapses() -> None:
    # A slot's live-out is the one reference outside the value DAG entirely, so a collapse reaches it only by hand:
    # the slot must carry its own live-in forward, and the schedule stays exact once the guard is pruned.
    class HeldByADeadGuard:
        def __init__(self) -> None:
            self.s = 0.0

        def __call__(self, x: float) -> float:
            if (x * 0.0) > 1.0:
                self.s = x
            return self.s

    result = _synth(HeldByADeadGuard().__call__, name="held_by_dead_guard")
    assert result.latency[1] is not None
    assert [(port.name, port.scalar_type) for port in result.output_ports] == [("state_s", FloatType(FMT))]
    sim = result.numerical_model.elaborate()
    reference = HeldByADeadGuard()
    for x in (3.0, -1.0, 0.0, 7.5):
        assert [float(value) for value in sim.run(x)] == [reference(x)] == [0.0]


def test_a_proven_break_kills_the_back_edge_and_collapses_the_carried_merges() -> None:
    # The latch becomes unreachable, so the header's loop-carried phis lose their latch arm and collapse. Distinct
    # from a loop deleted whole, where no merge has to be repaired at all, which the public latency cannot tell:
    # white-box.
    def breaks_on_the_first_trip(x: float, n: float) -> float:
        y = x
        t = n
        while t > 0.0:
            y = y + 1.0
            if (x * 0.0) <= 1.0:
                break
            t = t - 1.0
        return y

    # A zero budget keeps the loop's own test a real branch, so a phi remains to look at.
    hir = optimize(lower(breaks_on_the_first_trip, DEFAULT_UNROLL_MAX_TRIPS).hir, 0)
    assert (
        len([block for block in hir.blocks if isinstance(block.terminator, Branch)]) == 1
    ), "only the loop's own runtime test may survive; the break's guard is decided"
    (phi,) = [node for node in hir.nodes.values() if isinstance(node, Phi)]
    arms = sorted((hir.nodes[arm] for _pred, arm in phi.arms), key=lambda node: isinstance(node, Operation))
    assert [type(arm) for arm in arms] == [InPort, Operation], "the merge must be the untaken test against one trip"


def test_a_decided_branch_whose_arms_share_a_target_repairs_by_dropping_an_arm() -> None:
    # The untaken edge's successor survives via another edge, so nothing is deleted and the repair is the arm filter
    # alone. Built directly: the front end gives a merge two predecessors, and three is what leaves a phi behind.
    builder = HirBuilder()
    entry, dead, live, other, merge = (builder.block() for _ in range(5))
    builder.position_at(entry)
    x = builder.input("x", HirFloatType())
    flag = builder.input("flag", BoolType())
    builder.branch(builder.bool_const(False), dead, live)
    builder.position_at(dead)
    builder.jump(merge)
    builder.position_at(live)
    builder.branch(flag, other, merge)
    builder.position_at(other)
    builder.jump(merge)
    builder.position_at(merge)
    builder.output(
        "y",
        builder.phi(HirFloatType(), [(dead, builder.float_const(1.0)), (live, x), (other, builder.float_const(3.0))]),
    )
    builder.ret()

    hir = optimize(builder.finish(), 0)  # a zero budget keeps the surviving diamond a real branch, so a phi remains
    (phi,) = [node for node in hir.nodes.values() if isinstance(node, Phi)]
    assert [hir.nodes[arm] for _pred, arm in phi.arms] == [
        InPort("x", HirFloatType()),
        FloatConst(3.0),
    ], "the dead predecessor's arm must go and the other two must stay"


def never_uniform_until_the_latch_arm_is_rebuilt(x: float, n: float) -> float:
    step = x * 0.0 + 1.0
    t = n
    while t > 0.0:
        step = x * 0.0 + 1.0
        t = t - 1.0
    return x + step


@pytest.mark.parametrize(
    "kernel",
    [
        branch_boundary_kernel,
        const_branch_kernel,
        diamond_then_loop_kernel,
        overlap_spill_kernel,
        phi_swap_loop,
        equal_temperament,  # pruning leaves a merge only threading normalizes into a diamond, so one round misses it
        never_uniform_until_the_latch_arm_is_rebuilt,
    ],
    ids=lambda fn: fn.__name__,
)
def test_optimization_reaches_a_fixpoint_in_one_call(kernel: Callable[..., object]) -> None:
    # Compared whole, value ids included, since those drive the tie-breaks downstream.
    once = optimize(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, DEFAULT_IFCONV_MAX_OPS)
    assert optimize(once, DEFAULT_IFCONV_MAX_OPS) == once


def test_a_loop_phi_is_folded_once_its_latch_arm_has_been_rebuilt() -> None:
    # A phi is opened before its latch arm exists, so the round that emits it cannot see that every arm is one value.
    hir = optimize(
        lower(never_uniform_until_the_latch_arm_is_rebuilt, DEFAULT_UNROLL_MAX_TRIPS).hir, DEFAULT_IFCONV_MAX_OPS
    )
    # Only the counter's phi survives.
    assert [node.type for node in hir.nodes.values() if isinstance(node, Phi)] == [HirFloatType()]
    out = hir.nodes[hir.outputs[0].value]
    assert isinstance(out, Operation) and [hir.nodes[o] for o in out.operands] == [
        InPort("x", HirFloatType()),
        FloatConst(1.0),
    ]


def one_value_on_both_arms(x: float, d: float, c: bool) -> tuple[float, float]:
    if c:
        y = x * 1.0
        q = x / d
    else:
        y = x
        q = d
    return y, q


def test_a_merge_of_one_value_is_that_value() -> None:
    # The division keeps the diamond a real branch, so only the merge of `y` can go.
    hir = optimize(lower(one_value_on_both_arms, DEFAULT_UNROLL_MAX_TRIPS).hir, DEFAULT_IFCONV_MAX_OPS)
    assert hir.nodes[hir.outputs[0].value] == InPort("x", HirFloatType())
    assert len([node for node in hir.nodes.values() if isinstance(node, Phi)]) == 1


def test_a_collapsed_merge_is_substituted_into_a_later_merge() -> None:
    # Every later reference to a collapsed phi must follow, including an arm of a DIFFERENT block's phi -- the one
    # reference kind that is neither operand nor terminator. Built directly: the front end never emits this shape.
    builder = HirBuilder()
    entry, dead, live, first, left, right, second = (builder.block() for _ in range(7))
    builder.position_at(entry)
    x = builder.input("x", HirFloatType())
    flag = builder.input("flag", BoolType())
    builder.branch(builder.bool_const(False), dead, live)
    for arm in (dead, live):
        builder.position_at(arm)
        builder.jump(first)
    builder.position_at(first)
    merged = builder.phi(HirFloatType(), [(dead, builder.float_const(1.0)), (live, x)])
    builder.branch(flag, left, right)
    for arm in (left, right):
        builder.position_at(arm)
        builder.jump(second)
    builder.position_at(second)
    builder.output("y", builder.phi(HirFloatType(), [(left, merged), (right, builder.float_const(2.0))]))
    builder.ret()

    hir = optimize(builder.finish(), DEFAULT_IFCONV_MAX_OPS)
    out = hir.nodes[hir.outputs[0].value]
    assert isinstance(out, Operation) and isinstance(out.operator, FloatSelect)
    condition, chosen, other = out.operands
    assert [hir.nodes[condition], hir.nodes[chosen], hir.nodes[other]] == [
        InPort("flag", BoolType()),
        InPort("x", HirFloatType()),
        FloatConst(2.0),
    ], "the collapsed merge must reach the later merge as the value it stood for, not as a dangling reference"


@pytest.mark.parametrize(
    "value,held",
    [
        (0.0, 0.0),
        (math.inf, math.inf),
        (-math.inf, -math.inf),
        (1.0, 1.0),
        (9.313225746154785e-10, 9.313225746154785e-10),  # the smallest normal
        (4.656612873077393e-10, 9.313225746154785e-10),  # half of it, which ties upward to the smallest normal
    ],
    ids=lambda value: repr(value),
)
def test_a_literal_the_format_holds_is_carried_as_it_encodes(value: float, held: float) -> None:
    # An infinity is representable and so is a literal like any other; the tie at half the smallest normal rounds up
    # to a number the format holds rather than down to the zero it cannot carry for a nonzero literal.
    def f(x: float) -> float:
        return x + value

    sim = holoso.synthesize(f, OPTIONS, name="pinned_literal").numerical_model.elaborate()
    assert float(sim.run(0.0)[0]) == held


def test_a_divisor_whose_reciprocal_degrades_is_carried_apart() -> None:
    # 3e9 is representable but its reciprocal is not, and the reciprocal is what HIR's `x/c -> x*(1/c)` hands the
    # machine. Multiplying by it would answer zero for every input; carrying it as a significand this format holds
    # and an exponent no format bounds costs one operation and answers to the format's own precision.
    def f(x: float) -> float:
        return x / 3e9

    result = _synth(f, name="degrading_reciprocal")
    assert _instantiated(result) == {"mul", "mul_ilog2"}
    sim = result.numerical_model.elaborate()
    for x in (3e9, 1.5e9, 3e8):
        assert within(float(sim.run(x)[0]), x / 3e9, *default_tolerance(FMT, 2, magnitude=x / 3e9)), x


def test_a_state_slot_nothing_reads_is_not_refused_over_its_reset() -> None:
    # The slot is dead code, so its reset is never judged.
    class UnreadTinyReset:
        def __init__(self) -> None:
            self.s = 1e-12

        def __call__(self, x: float) -> float:
            self.s = x
            return x + 1.0

    sim = _synth(UnreadTinyReset().__call__, name="unread_tiny_reset").numerical_model.elaborate()
    reference = UnreadTinyReset()
    for x in (0.5, -2.0):
        assert [float(value) for value in sim.run(x)] == [reference(x), reference.s]


def test_a_state_slot_nothing_reads_costs_nothing() -> None:
    # A slot is observable only through its read, a public attribute's `state_` port being an ordinary output of its
    # live-out: an unread private slot takes the cone computing it along, and an unread public one keeps only its port.
    class Unread:
        def __init__(self) -> None:
            self._last = 0.0
            self.shown = 0.0

        def __call__(self, x: float, y: float) -> float:
            self._last = y * 7.0
            self.shown = x - y
            return x + y

    result = _synth(Unread().__call__, name="unread_slots")
    assert _instantiated(result) == {"add"}
    assert [port.name for port in result.output_ports] == ["out_0", "state_shown"]
    sim = result.numerical_model.elaborate()
    reference = Unread()
    for x, y in [(1.0, 2.0), (3.5, -1.25), (-0.5, 0.75)]:
        want = [reference(x, y), reference.shown]
        assert [float(value) for value in sim.run(x, y)] == want


def test_a_bselect_repeating_its_condition_reduces_to_a_gate() -> None:
    # `if c: r = a` over a boolean leaves bselect(c, a, c) -- Python's eager `and` shape written as a branch --
    # and its dual leaves bselect(c, c, b). The shape alone cannot tell an `and` rewritten as an `or`; only the
    # truth table can, so both are scored against CPython over the full input cube.
    def gate_shapes(c: bool, a: bool, b: bool) -> tuple[bool, bool]:
        r1 = c
        if c:
            r1 = a
        r2 = b
        if c:
            r2 = c
        return r1, r2

    result = _synth(gate_shapes)
    assert result.latency[1] is not None
    operators = [node.operator for node in _hir_of(gate_shapes).nodes.values() if isinstance(node, Operation)]
    assert not any(isinstance(op, BoolSelect) for op in operators), "a condition-repeating bselect survived"
    assert any(isinstance(op, BoolAnd) for op in operators) and any(isinstance(op, BoolOr) for op in operators)
    sim = result.numerical_model.elaborate()
    for combo in itertools.product([False, True], repeat=3):
        assert list(sim.run(*combo)) == list(gate_shapes(*combo)), combo


def test_a_boolean_contradiction_settles_the_guard_it_forms() -> None:
    # The boolean dual of `i & ~i`: `c and not c` is the conjunction's absorbing element, so the arm it guards is
    # pruned and the division with it, exactly as the integer spelling already is.
    def contradiction(x: float, y: float) -> float:
        c = x > y
        if c and not c:
            return x / y
        return x

    result = _synth(contradiction)
    assert result.latency[1] is not None, "the guard survived"
    assert _instantiated(result) == set(), "the arm a contradiction guards survived"
    sim = result.numerical_model.elaborate()
    for x, y in ((3.0, 1.0), (-1.0, 2.0), (0.0, 0.0)):
        assert float(sim.run(x, y)[0]) == x
