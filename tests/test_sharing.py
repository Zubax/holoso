"""
The rewrites that share work rather than rewriting one expression in place.

Op counts are asserted on MIR rather than on the emitted Verilog because an operator is one module however many times it
fires, so the RTL cannot tell six divisions from four. Values are asserted against exact references wherever a rule
changes the rounding, and against the un-rewritten spelling wherever it must not.
"""

import collections
import dataclasses
import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest
import zkf

import holoso
from holoso import (
    FloatFormat,
    FloatValue,
    OperatorOptions,
    Options,
)
from holoso._eel import lower
from holoso._mir import MirOperation, MirPhi
from holoso._mir import lower as lower_to_mir

from ._modelref import (
    hardware_name,
    DEFAULT_UNROLL_MAX_TRIPS,
    build_lir,
    default_tolerance,
    mir_options,
    within,
)
from . import _options as lean
from ._public import instance_count

FMT = FloatFormat(8, 18)
_FMA = zkf.Fma(fmt=FMT, wmultiplier=lean.WMULTIPLIER)


def _options(*, fma: bool) -> Options:
    return Options(
        operator=OperatorOptions(
            fcmp=lean.fcmp(),
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fdivsqrt=lean.fdivsqrt(),
            fmul_ilog2=lean.fmul_ilog2(),
            ffma=lean.ffma() if fma else None,
        ),
        ffmt=FMT,
        wmultiplier=lean.WMULTIPLIER,
    )


def _mnemonics(fn: Callable[..., object], options: Options) -> collections.Counter[str]:
    hir = lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir
    mir = lower_to_mir(hir, mir_options(options))
    counts: collections.Counter[str] = collections.Counter()
    for block in mir.blocks:
        for vid in block.operations:
            node = mir.nodes[vid]
            assert isinstance(node, MirOperation)
            counts[hardware_name(node.primitive)] += 1
    return counts


def _schedule(fn: Callable[..., object], options: Options, name: str) -> tuple[int, int]:
    """The shipped program's schedule."""
    lir = build_lir(lower_to_mir(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), name)
    return lir.min_latency, lir.last_pc


def _run(fn: Callable[..., object], options: Options, name: str, *args: float) -> tuple[float, ...]:
    model = holoso.synthesize(fn, options, name=name).numerical_model.elaborate()
    return tuple(float(v) for v in model.run(*args))


def _quantized(value: float) -> float:
    return float(FMT.encode(value))


def _fused_bits(a: float, b: float, c: float) -> int:
    return _FMA.evaluate(*(FMT.encode(value) for value in (a, b, c))).bits


def _fused_model(fn: Callable[..., object], name: str) -> holoso.NumericalSimulator:
    return holoso.synthesize(fn, _options(fma=True), name=name).numerical_model.elaborate()


def _bits(model: holoso.NumericalSimulator, *args: float) -> list[int]:
    return [value.bits for value in model.run(*args) if isinstance(value, FloatValue)]


def test_a_negated_factor_negates_the_product() -> None:
    # `(-a)*b` is `-(a*b)` however the negation is spelled, so every one of these is the one multiplication `a*b` is.
    def spelled(a: float, b: float, c: float) -> tuple[float, float, float, float, float]:
        return (-a) * b, a * b, c + a * (0.0 - b), (a * -1.0) * b, math.fma(-a, b, c)

    def plain(a: float, b: float, c: float) -> tuple[float, float, float, float, float]:
        return -(a * b), a * b, c - a * b, -(a * b), c - a * b

    options = _options(fma=False)
    assert _mnemonics(spelled, options) == collections.Counter({"fmul": 1, "fadd": 1})
    for a, b, c in [(0.1, 0.7, 2.5), (-3.0, 7.0, 1e-3), (1e3, -1e-3, -1.0)]:
        product = _quantized(_quantized(a) * _quantized(b))
        difference = _quantized(_quantized(c) - product)
        want = (-product, product, difference, -product, difference)
        assert _run(spelled, options, "negated_factor", a, b, c) == want
        assert _run(plain, options, "negated_product", a, b, c) == want


def test_a_fused_product_by_a_constant_composes_with_the_scaling_under_it() -> None:
    # `fma(a*2, 3, c)` is `fma(a, 6, c)`, as `(a*2)*3 + c` written apart is `a*6 + c`: no scaler fires.
    def kernel(a: float, c: float) -> float:
        return math.fma(a * 2.0, -3.0, c)

    assert _mnemonics(kernel, _options(fma=True)) == collections.Counter({"ffma": 1})
    model = _fused_model(kernel, "composed_fma")
    rng = np.random.default_rng(0xC0)
    for _ in range(100):
        a, c = (float(np.float32(rng.standard_normal() * 7)) for _ in range(2))
        assert _bits(model, a, c) == [_fused_bits(a, -6.0, c)], (a, c)


def test_a_fused_product_composes_onto_a_scaling_another_consumer_keeps() -> None:
    # `t` is read twice and stays, yet `fma(t, 3, c)` is `fma(a, 15, c)`, as `t*3 + c` written apart is `a*15 + c`.
    def kernel(a: float, c: float) -> tuple[float, float]:
        t = a * 5.0
        return math.fma(t, 3.0, c), t

    assert _mnemonics(kernel, _options(fma=True)) == collections.Counter({"ffma": 1, "fmul": 1})
    model = _fused_model(kernel, "composed_shared")
    rng = np.random.default_rng(0xC1)
    for _ in range(100):
        a, c = (float(np.float32(rng.standard_normal() * 7)) for _ in range(2))
        assert _bits(model, a, c) == [_fused_bits(a, 15.0, c), FMT.encode(_quantized(a) * 5.0).bits], (a, c)


def test_a_fused_product_and_an_addend_scaled_alike_are_one_scaling_of_their_sum() -> None:
    # `fma(a, 3, 3*c)` is `3*(c + a)`, as `3*c + 3*a` written apart is: the sum the algebra leaves is not fused.
    def fused(a: float, c: float) -> float:
        return math.fma(a, 3.0, 3.0 * c)

    def apart(a: float, c: float) -> float:
        return 3.0 * c + 3.0 * a

    assert _mnemonics(fused, _options(fma=True)) == collections.Counter({"fadd": 1, "fmul": 1})
    fused_model, apart_model = _fused_model(fused, "factored_fma"), _fused_model(apart, "factored_apart")
    for a, c in [(0.1, 0.7), (7.7, 0.3), (-2.5, 1e-3)]:
        want = [FMT.encode(3.0 * _quantized(_quantized(a) + _quantized(c))).bits]
        assert _bits(fused_model, a, c) == _bits(apart_model, a, c) == want, (a, c)


def test_a_sum_cancels_across_a_fused_product_by_a_constant() -> None:
    # An fma by a constant is the terms it adds: `fma(a, 3, 2*a)` is `5*a`, and `fma(a, 1e-3, b) - b` is `1e-3*a`
    # where the fused sum, subtracted from, keeps none of the product's digits.
    def gathered(a: float) -> float:
        return math.fma(a, 3.0, 2.0 * a)

    def cancelled(a: float, b: float) -> float:
        return math.fma(a, 1e-3, b) - b

    assert _mnemonics(gathered, _options(fma=True)) == collections.Counter({"fmul": 1})
    assert _run(gathered, _options(fma=True), "gathered_fma", 1.25) == (6.25,)
    assert _mnemonics(cancelled, _options(fma=True)) == collections.Counter({"fmul": 1})
    (got,) = _run(cancelled, _options(fma=True), "cancelled_fma", 1.0, 1000.0)
    assert within(got, 1e-3, *default_tolerance(FMT, 2, magnitude=1e-3))


def _two_divides(x: float, y: float) -> tuple[float, float]:
    return 1.0 / y, x / y


def test_a_division_is_answered_from_a_reciprocal_already_computed() -> None:
    counts = _mnemonics(_two_divides, _options(fma=False))
    assert counts["fdivsqrt"] == 1 and counts["fmul"] == 1
    for x, y in ((3.0, 7.0), (7.0, 3.0), (5.0, 6.0)):
        recip, quotient = _run(_two_divides, _options(fma=False), "shared_recip", x, y)
        assert quotient != _quantized(x / y), "the vector must tell the shared reciprocal from a second divide"
        assert recip == _quantized(1.0 / y)
        assert quotient == _quantized(x * recip), "the quotient is the product with the shared reciprocal"


def test_a_reciprocal_of_a_product_uses_the_reciprocals_of_its_factors() -> None:
    def kernel(x: float, m: float) -> tuple[float, float, float]:
        return 1.0 / m, 1.0 / (m * m), x / (m * m)

    counts = _mnemonics(kernel, _options(fma=False))
    assert counts["fdivsqrt"] == 1 and counts["fmul"] == 2


def test_reciprocal_of_a_product_parts_company_at_zero_times_infinity() -> None:
    # The license this rewrite needs, pinned: `1/(p*q)` is `1/0`, hence an infinity, where `(1/p)*(1/q)` is
    # `inf*0`, hence zero. The rewritten kernel answers the latter.
    def kernel(p: float, q: float) -> tuple[float, float, float]:
        return 1.0 / p, 1.0 / q, 1.0 / (p * q)

    _, _, joint = _run(kernel, _options(fma=False), "recip_zero_inf", 0.0, math.inf)
    assert joint == 0.0


def test_divisions_without_a_reciprocal_are_left_alone() -> None:
    # Introducing a reciprocal here would add an operation, so two divisions stay two divisions.
    def kernel(a: float, b: float, y: float) -> tuple[float, float]:
        return a / y, b / y

    assert _mnemonics(kernel, _options(fma=False))["fdivsqrt"] == 2


def test_the_sharing_passes_do_not_strand_a_reciprocal_between_them() -> None:
    # The collapse answers `same` as `a`, retiring the reciprocal's only reader. Running both passes over one settled
    # graph would let `x/y` adopt the reciprocal first and strand it a moment later, demanding an absent multiplier.
    def kernel(a: float, x: float, y: float) -> tuple[float, float]:
        reciprocal = 1.0 / y
        same = (a + reciprocal) - reciprocal
        return same, x / y

    options = Options(operator=OperatorOptions(fadd=lean.fadd(), fdivsqrt=lean.fdivsqrt()), ffmt=FMT, wmultiplier=18)
    model = holoso.synthesize(kernel, options, name="sharing_order").numerical_model.elaborate()
    assert tuple(float(v) for v in model.run(5.0, 6.0, 3.0)) == (5.0, 2.0)


def test_a_reciprocal_the_round_would_delete_is_not_adopted() -> None:
    # `z` folds to zero, which kills the reciprocal -- but only in a later round. Adopting it on the strength of a
    # liveness that has not settled would trade one division for a division and a multiply.
    def kernel(x: float, y: float) -> float:
        r = 1.0 / y
        z = 0.0 * r
        return x / y + z

    counts = _mnemonics(kernel, _options(fma=False))
    assert counts["fdivsqrt"] == 1 and counts["fmul"] == 0


def test_an_infinite_constant_leaves_a_sum_opaque() -> None:
    # An infinity is a value here and no rational names it, so a sum holding one is shared with nothing.
    inf = math.inf

    def kernel(x: float) -> tuple[float, float]:
        return x + inf, 2.0 * x + 2.0 * inf

    assert _mnemonics(kernel, _options(fma=False))["fadd"] == 2


def _equal_scales(x: float, y: float) -> float:
    return 3.0 * x + 3.0 * y


def _opposite_scales(x: float, y: float) -> float:
    return 3.0 * x + (-3.0) * y


def _differing_exponents(x: float, y: float) -> float:
    return 3.0 * x + 6.0 * y


def _pow2_through_a_negation(x: float, y: float) -> float:
    return 2.0 * x + (-2.0) * y


@pytest.mark.parametrize(
    "kernel,expected",
    [
        (_equal_scales, {"fmul": 1, "fadd": 1}),
        (_opposite_scales, {"fmul": 1, "fadd": 1}),
        (_pow2_through_a_negation, {"fmul_ilog2": 1, "fadd": 1}),
    ],
    ids=["equal", "opposite-sign", "power-of-two-through-a-negation"],
)
def test_a_common_significand_is_factored_out_of_a_sum(
    kernel: Callable[[float, float], float], expected: dict[str, int]
) -> None:
    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter(expected)


def test_factoring_declines_where_it_removes_nothing() -> None:
    # Carrying an exponent step inside retires nothing: it swaps a multiply for a scaler and moves the multiply
    # behind the addition. `3x + 6y` tells the two apart: factored it would read fmul + fmul_ilog2 + fadd.
    assert _mnemonics(_differing_exponents, _options(fma=False)) == collections.Counter({"fmul": 2, "fadd": 1})


def test_factoring_declines_where_the_scalings_are_read_elsewhere() -> None:
    # Both negations are single-use but the scalers beneath them are not, so factoring would add an operation.
    def kernel(x: float, y: float) -> tuple[float, float, float]:
        t = 2.0 * x
        s = 2.0 * y
        return -t + -s, t, s

    assert _mnemonics(kernel, _options(fma=False))["fmul_ilog2"] == 2


def test_factoring_leaves_an_addend_the_fold_already_answered() -> None:
    # `known * 0.52` has both operands known, so constant evaluation settles it and no identity may reach past it.
    # Factoring the common scale out would recompute it as `(0.52 + y) * 0.52`.
    narrow = FloatFormat(3, 4)

    def kernel(x: float, y: float) -> float:
        known = x * 0.0 + 0.52
        return known * 0.52 + y * 0.52

    options = Options(operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()), ffmt=narrow, wmultiplier=18)
    model = holoso.synthesize(kernel, options, name="folded_addend").numerical_model.elaborate()
    (got,) = model.run(3.0, 0.0)
    assert isinstance(got, FloatValue)
    assert got.bits == narrow.encode(0.52 * 0.52).bits


def test_a_deeply_nested_product_divisor_builds_its_reciprocal() -> None:
    # Expanding a nested divisor's reciprocal by recursion exceeds the interpreter's limit well inside the
    # unrolling budget, on a kernel shape that is entirely ordinary. The allocation's quality is beside the point.
    def kernel(x: float, y: float) -> float:
        product = x
        total = 1.0 / x + 1.0 / y
        for _ in range(990):
            product = product * y
            total = total + 1.0 / product
        return total

    options = dataclasses.replace(_options(fma=False), regalloc_effort=0)
    model = holoso.synthesize(kernel, options, name="deep_divisor").numerical_model.elaborate()
    assert float(model.run(1.0, 1.0)[0]) == 992.0


def test_a_sum_of_one_value_is_a_scaling_of_it() -> None:
    # The single-term form `{x: 3}` is one multiply rather than two additions -- the general case of `x + x -> 2x`.
    def kernel(x: float) -> float:
        return x + x + x

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1})
    assert _run(kernel, _options(fma=False), "thrice", 1.5) == (4.5,)


def test_a_cancelling_difference_is_answered_by_its_remainder() -> None:
    # The difference keeps none of its operands' digits; the form knows the remainder exactly.
    def kernel(x: float) -> float:
        return x - 0.999 * x

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1})
    got = _run(kernel, _options(fma=False), "cancelling", 1.0)[0]
    assert got == _quantized(1.0 - 0.999), f"{got} is not the exact remainder rounded once"


def test_a_sum_that_cancels_entirely_needs_no_operation() -> None:
    def restored(x: float, y: float) -> float:
        return (x + y) - y

    def offset(x: float) -> float:
        return (x + 1.0) - x

    def erased(x: float, y: float) -> float:
        # Every term cancels; the float64 oracle's -1.0 at these magnitudes is its own rounding.
        return (x + y) - x - y

    assert _mnemonics(restored, _options(fma=False)) == collections.Counter()
    assert _mnemonics(offset, _options(fma=False)) == collections.Counter()
    assert _mnemonics(erased, _options(fma=False)) == collections.Counter()
    assert _run(restored, _options(fma=False), "restored", 3.25, 1e9) == (3.25,)
    assert _run(offset, _options(fma=False), "offset", 1e9) == (1.0,)
    assert _run(erased, _options(fma=False), "erased", 1e20, 1.0) == (0.0,)


def test_a_form_the_pass_gave_up_on_is_not_read_as_a_scaling_of_itself() -> None:
    # The fused decay outgrows the bit limit, and the form given up on at the fused node reads as `1 * itself`;
    # answering it would multiply by a value defined nowhere.
    def decay(x: float, y: float) -> float:
        p = x
        for _ in range(120):
            p = math.fma(0.9, p, y)
        return p

    (got,) = _run(decay, _options(fma=True), "decay", 1.0, 0.5)
    assert got == pytest.approx(decay(1.0, 0.5), rel=1e-4)


def test_a_cancellation_holds_with_coefficients_near_the_bit_limit() -> None:
    # Fifty trips of a 0.9 decay give coefficients of some two thousand bits, half the limit; an estimate of their
    # size that ran past it would give the forms up and keep the difference.
    def kernel(x: float, y: float) -> float:
        perturbed, nominal = x, 0.0
        for _ in range(50):
            perturbed = 0.9 * perturbed + y
            nominal = 0.9 * nominal + y
        return perturbed - nominal

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1})


def test_a_sum_cancels_however_many_terms_it_carries() -> None:
    def kernel(x: float, y: float) -> float:
        total = y
        p = x
        for _ in range(100):
            p = p * x
            total = total + p
        p = x
        for _ in range(100):
            p = p * x
            total = total - p
        return total

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter()
    assert _run(kernel, _options(fma=False), "hundred_terms", 1.5, 2.0) == (2.0,)


def _relations_over_one_pair(x: float) -> tuple[bool, bool]:
    return 3.0 == x, 3.0 < x  # written constant-first, both of them


def _relations_in_mixed_spelling(x: float) -> tuple[bool, bool]:
    return x == 3.0, 3.0 < x


def test_relations_over_one_pair_keep_the_pair() -> None:
    # Settling the constant on the right mirrors the ordering relation too, so `3.0 < x` and `x > 3.0` fire once.
    options = _options(fma=False)
    for kernel in (_relations_over_one_pair, _relations_in_mixed_spelling):
        assert _schedule(kernel, options, kernel.__name__)[0] == 4
        model = holoso.synthesize(kernel, options, name=kernel.__name__).numerical_model.elaborate()
        for x in (2.0, 3.0, 4.0):
            assert tuple(model.run(x)) == (x == 3.0, 3.0 < x), (kernel.__name__, x)


def _float_relations(a: float, b: float) -> tuple[bool, bool, bool, bool, bool, bool]:
    return a < b, a >= b, a > b, a <= b, a == b, a != b


def _float_ordering(a: float, b: float) -> bool:
    return a < b


def _int_relations(a: int, b: int) -> tuple[bool, bool, bool, bool, bool, bool]:
    return a < b, a >= b, a > b, a <= b, a == b, a != b


def _int_ordering(a: int, b: int) -> bool:
    return a < b


def _float_ordering_both_ways(a: float, b: float) -> tuple[bool, bool]:
    return a < b, b < a


def _int_ordering_both_ways(a: int, b: int) -> tuple[bool, bool]:
    return a < b, b < a


@pytest.mark.parametrize(
    ("relations", "ordering", "pairs"),
    [
        (_float_relations, _float_ordering, [(1.0, 2.0), (2.0, 2.0), (3.0, -1.0)]),
        (_int_relations, _int_ordering, [(1, 2), (2, 2), (3, -1)]),
        (_float_ordering_both_ways, _float_ordering, [(1.0, 2.0), (2.0, 2.0), (3.0, -1.0)]),
        (_int_ordering_both_ways, _int_ordering, [(1, 2), (2, 2), (3, -1)]),
    ],
)
def test_the_relations_of_one_pair_ride_one_firing(
    relations: Callable[..., tuple[bool, ...]], ordering: Callable[..., bool], pairs: list[tuple[float, float]]
) -> None:
    # The six relations of a pair are three flags of one firing, each flag landing wherever its relation or its
    # complement is read, so they cost what one does; `b < a` is `a > b`, the other flag that orders the pair.
    options = _options(fma=False)
    result = holoso.synthesize(relations, options, name="relations")
    assert result.latency == holoso.synthesize(ordering, options, name="ordering").latency
    model = result.numerical_model.elaborate()
    for a, b in pairs:
        assert tuple(bool(value) for value in model.run(a, b)) == relations(a, b)


def _both_polarities_of_one_flag(a: float, b: float) -> tuple[bool, bool]:
    return a < b, a >= b


def _one_flag_and_its_not(a: float, b: float) -> tuple[bool, bool]:
    lt = a < b
    return lt, not lt


def test_a_flag_and_its_complement_hold_one_register() -> None:
    # The complement is a NOT folded into its reader, however the kernel spells it.
    options = _options(fma=False)
    spelled = build_lir(
        lower_to_mir(lower(_both_polarities_of_one_flag, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), "spelled"
    )
    negated = build_lir(
        lower_to_mir(lower(_one_flag_and_its_not, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), "negated"
    )
    assert spelled.bool_register_count == negated.bool_register_count


def _one_gate_spelled_two_ways(c: bool, a: float, b: float) -> tuple[bool, bool]:
    return c and (a >= b), c and not (a < b)


def _one_gate_read_twice(c: bool, a: float, b: float) -> tuple[bool, bool]:
    gate = c and (a >= b)
    return gate, gate


def test_a_gate_over_a_flag_and_over_its_complement_spelled_alike_is_one_gate() -> None:
    # Once `a >= b` and `not (a < b)` are one value, the two gates over them read the same operands and are one.
    options = _options(fma=False)
    lirs = [
        build_lir(lower_to_mir(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), fn.__name__)
        for fn in (_one_gate_spelled_two_ways, _one_gate_read_twice)
    ]
    gates = [sum(len(block.inline_ops) for block in lir.blocks) for lir in lirs]
    assert gates[0] == gates[1]


def _flag_read_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[bool, bool]:
    lt = a < b
    ge = a >= b
    if c:
        f = ge
    else:
        f = x < y
    return lt, f


def _flag_unread_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[bool, bool]:
    ge = a >= b
    if c:
        f = ge
    else:
        f = x < y
    return c, f


def _transaction_cycles(model: holoso.NumericalSimulator, *inputs: bool | float) -> int:
    model.set_inputs(*inputs)
    while not model.in_ready:
        model.tick(in_valid=False, out_ready=True)
    model.tick(in_valid=True, out_ready=True)
    cycles = 1
    while not model.out_valid:
        model.tick(in_valid=True, out_ready=True)
        cycles += 1
    return cycles


def _product_read_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    p = a * b
    if c:
        f = p
    else:
        f = x + y
    return p, f


def _product_unread_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    p = a * b
    if c:
        f = p
    else:
        f = x + y
    return x, f


def _quotient_read_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    q = a / b
    if c:
        f = q
    else:
        f = x + y
    return q, f


def _quotient_unread_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    q = a / b
    if c:
        f = q
    else:
        f = x + y
    return x, f


def _gate_read_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[bool, bool]:
    g = (a < b) != (x < y)
    if c:
        f = g
    else:
        f = x < a
    return g, f


def _gate_unread_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[bool, bool]:
    g = (a < b) != (x < y)
    if c:
        f = g
    else:
        f = x < a
    return c, f


def _cast_read_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    g = float(a < b)
    if c:
        f = g
    else:
        f = x + y
    return g, f


def _cast_unread_past_the_merge(c: bool, a: float, b: float, x: float, y: float) -> tuple[float, float]:
    g = float(a < b)
    if c:
        f = g
    else:
        f = x + y
    return x, f


_PAST_THE_MERGE = [
    pytest.param(_flag_read_past_the_merge, _flag_unread_past_the_merge, {}, id="flag"),
    pytest.param(
        _flag_read_past_the_merge,
        _flag_unread_past_the_merge,
        {"stage_input": 0, "stage_output": 0},
        id="flag-combinational",
    ),
    pytest.param(
        _flag_read_past_the_merge, _flag_unread_past_the_merge, {"stage_input": 1, "stage_output": 1}, id="flag-staged"
    ),
    pytest.param(_product_read_past_the_merge, _product_unread_past_the_merge, {}, id="product"),
    pytest.param(_quotient_read_past_the_merge, _quotient_unread_past_the_merge, {}, id="quotient"),
    pytest.param(_gate_read_past_the_merge, _gate_unread_past_the_merge, {}, id="inline-gate"),
    pytest.param(_cast_read_past_the_merge, _cast_unread_past_the_merge, {}, id="inline-cast"),
]


@pytest.mark.parametrize("read, unread, comparator", _PAST_THE_MERGE)
def test_a_value_read_past_a_merge_costs_the_merge_arm_nothing(
    read: Callable[..., tuple[bool | float, ...]],
    unread: Callable[..., tuple[bool | float, ...]],
    comparator: dict[str, int],
) -> None:
    # The value lands twice from its one producer, once where the merge arm installs it, so reading it past the merge
    # as well costs that arm no copy.
    lean_options = _options(fma=False)
    operator = dataclasses.replace(lean_options.operator, fcmp=lean.fcmp(**comparator))
    options = dataclasses.replace(lean_options, operator=operator, ifconv_max_ops=0)
    results = [holoso.synthesize(kernel, options, name=kernel.__name__.strip("_")) for kernel in (read, unread)]
    paths = []
    for result in results:
        model = result.numerical_model.elaborate()
        paths.append([_transaction_cycles(model, c, 1.0, 2.0, 3.0, 4.0) for c in (True, False)])
    assert paths[0] == paths[1]
    assert len({instance_count(r.verilog_output.verilog, "fcmp") for r in results}) == 1
    model = results[0].numerical_model.elaborate()
    for vector in ((True, 1.0, 2.0, 0.0, 0.0), (False, 0.0, 0.5, 2.0, 1.0), (True, 2.0, 2.0, 1.0, 3.0)):
        assert tuple(float(v) for v in model.run(*vector)) == tuple(float(v) for v in read(*vector))


def _complement_returned_early_twice(
    c: bool, d: bool, a: float, b: float, x: float, y: float
) -> tuple[bool, bool, bool, bool]:
    p = a < b
    if c:
        return p, not p, c, d
    if d:
        return p, not p, c, d
    return p, x < y, x == a, y == b


def test_one_landing_serves_every_arm_that_takes_it() -> None:
    # Both early returns take `not p` into one merged register, so its one extra landing spares both their copies.
    lean_options = _options(fma=False)
    operator = dataclasses.replace(lean_options.operator, fcmp=lean.fcmp(instances=2))
    options = dataclasses.replace(lean_options, operator=operator, ifconv_max_ops=0)
    kernel = _complement_returned_early_twice
    model = holoso.synthesize(kernel, options, name="early").numerical_model.elaborate()
    paths = [_transaction_cycles(model, c, d, 1.0, 2.0, 3.0, 4.0) for c, d in ((True, False), (False, True))]
    assert paths[0] == paths[1]
    for c, d in ((True, False), (False, True), (False, False)):
        assert tuple(bool(v) for v in model.run(c, d, 1.0, 2.0, 3.0, 1.0)) == kernel(c, d, 1.0, 2.0, 3.0, 1.0)


def _flag_and_complement_carried(n: int, a: float, b: float) -> tuple[bool, bool]:
    f = False
    g = False
    i = 0
    while i < n:
        lt = a < b
        g = lt
        f = not lt
        a = a + 1.0
        i += 1
    return f, g


def _two_flags_carried(n: int, a: float, b: float) -> tuple[bool, bool]:
    f = False
    g = False
    i = 0
    while i < n:
        lt = a < b
        g = a > b
        f = not lt
        a = a + 1.0
        i += 1
    return f, g


def test_a_flag_carried_beside_its_complement_costs_the_latch_nothing() -> None:
    # The flag lands in both loop-carried registers from its one firing, as two flags of the firing do.
    options = dataclasses.replace(_options(fma=False), ifconv_max_ops=0)
    trips = []
    for kernel in (_flag_and_complement_carried, _two_flags_carried):
        model = holoso.synthesize(kernel, options, name=kernel.__name__.strip("_")).numerical_model.elaborate()
        trips.append([_transaction_cycles(model, n, 1.0, 2.0) for n in (0, 1, 3)])
    assert trips[0] == trips[1]
    model = holoso.synthesize(_flag_and_complement_carried, options, name="carried").numerical_model.elaborate()
    for n in (0, 1, 3):
        assert tuple(bool(v) for v in model.run(n, 1.0, 2.5)) == _flag_and_complement_carried(n, 1.0, 2.5)


def _branch_on_a_flags_complement(a: float, b: float, x: float, y: float) -> tuple[bool, float]:
    lt = a < b
    if a >= b:
        r = x / y
    else:
        r = x - y
    return lt, r


def test_a_branch_on_a_merged_complement_takes_its_own_target() -> None:
    # `a >= b` is the flag `a < b` read inverted, which a branch does by exchanging its targets; the division keeps the
    # branch from being converted to a select.
    model = holoso.synthesize(
        _branch_on_a_flags_complement, _options(fma=False), name="branch"
    ).numerical_model.elaborate()
    for vector in ((1.0, 2.0, 3.0, 4.0), (2.0, 1.0, 3.0, 4.0), (2.0, 2.0, 1.0, 2.0)):
        assert tuple(float(v) for v in model.run(*vector)) == tuple(
            float(v) for v in _branch_on_a_flags_complement(*vector)
        )


class _ComplementOfTheStateItWrites:
    def __init__(self) -> None:
        self._below = False

    def step(self, a: float, b: float) -> tuple[bool, bool]:
        was = self._below
        over = a >= b
        self._below = a < b
        return was, over


def test_a_state_slot_takes_the_complement_it_is_written_with() -> None:
    sim = holoso.synthesize(_ComplementOfTheStateItWrites().step, _options(fma=False), name="slot")
    model, reference = sim.numerical_model.elaborate(), _ComplementOfTheStateItWrites()
    for a, b in ((1.0, 2.0), (2.0, 1.0), (1.0, 1.0), (0.0, 3.0)):
        assert tuple(bool(v) for v in model.run(a, b)) == reference.step(a, b)


class _FlagOfTwoReaders:
    def __init__(self) -> None:
        self._limit = 3
        self._muted = False
        self._last = False

    def step(self, level: int, floor: int, hold: bool) -> tuple[bool, bool]:
        low = floor > level
        if hold:
            self._muted = True
        else:
            self._last = not low
            low = not (floor > self._limit)
        return low, not self._last


def test_a_landing_whose_twin_still_copies_is_given_up() -> None:
    options = _options(fma=False)
    stages = dataclasses.replace(options.operator, iadds=holoso.IAddsOptions(stage_output=1))
    options = dataclasses.replace(options, operator=stages, ifconv_max_ops=0)
    model = holoso.synthesize(_FlagOfTwoReaders().step, options, name="given_up").numerical_model.elaborate()
    reference = _FlagOfTwoReaders()
    for vector in itertools.product((0, 2, 4), (1, 4), (True, False)):
        assert tuple(bool(v) for v in model.run(*vector)) == reference.step(*vector)


def _equality_spelled_as_a_not(p: bool, q: bool, b: float, d: float, n: int) -> bool:
    g = not p
    i = 0
    while i < n:
        if (not q) or p:
            q = not (b != d)
        else:
            q = g
        i += 1
    return q


def _equality_spelled_plain(p: bool, q: bool, b: float, d: float, n: int) -> bool:
    g = not p
    i = 0
    while i < n:
        if (not q) or p:
            q = b == d
        else:
            q = g
        i += 1
    return q


def test_a_flag_every_reader_inverts_builds_as_its_complement_spelled() -> None:
    # Every reader of `b != d` inverts it, so it lands inverted at its producer: the flag `b == d` would be.
    options = dataclasses.replace(_options(fma=False), ifconv_max_ops=0, wint_min=8)
    vectors = [(p, q, 1.0, d, 3) for p in (True, False) for q in (True, False) for d in (1.0, 2.0)]
    models = [
        holoso.synthesize(kernel, options, name=kernel.__name__.strip("_")).numerical_model.elaborate()
        for kernel in (_equality_spelled_as_a_not, _equality_spelled_plain)
    ]
    assert [_transaction_cycles(models[0], *v) for v in vectors] == [
        _transaction_cycles(models[1], *v) for v in vectors
    ]
    for vector in vectors:
        assert bool(models[0].run(*vector)[0]) == _equality_spelled_as_a_not(*vector)


def _complement_in_each_arm(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a >= b
    else:
        f = x >= y
    return f


def _not_after_the_merge(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a < b
    else:
        f = x < y
    return not f


def _complement_beside_a_flag(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a >= b
    else:
        f = x < y
    return f


def _not_beside_a_flag(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = not (a < b)
    else:
        f = x < y
    return f


def _flag_beside_a_flag(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a < b
    else:
        f = x < y
    return f


def _complement_beside_a_constant(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a >= b
    else:
        f = True
    return f


def _flag_beside_a_constant(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = a < b
    else:
        f = True
    return f


def _complement_round_a_loop(c: bool, a: float, b: float, x: float, y: float) -> bool:
    f = a >= b
    while a < 10.0:
        a = a + 1.0
        f = a >= b
    return f


def _flag_round_a_loop(c: bool, a: float, b: float, x: float, y: float) -> bool:
    f = a < b
    while a < 10.0:
        a = a + 1.0
        f = a < b
    return f


def _not_in_each_arm(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = not (a < b)
    else:
        f = not (x < y)
    return f


def _not_beside_a_constant(c: bool, a: float, b: float, x: float, y: float) -> bool:
    if c:
        f = not (a < b)
    else:
        f = True
    return f


def _not_round_a_loop(c: bool, a: float, b: float, x: float, y: float) -> bool:
    f = not (a < b)
    while a < 10.0:
        a = a + 1.0
        f = not (a < b)
    return f


@pytest.mark.parametrize(
    "inverted, plain",
    [
        (_complement_in_each_arm, _not_after_the_merge),
        (_not_in_each_arm, _not_after_the_merge),
        (_not_beside_a_constant, _flag_beside_a_constant),
        (_not_round_a_loop, _flag_round_a_loop),
        (_complement_beside_a_flag, _flag_beside_a_flag),
        (_not_beside_a_flag, _flag_beside_a_flag),
        (_complement_beside_a_constant, _flag_beside_a_constant),
        (_complement_round_a_loop, _flag_round_a_loop),
    ],
    ids=lambda kernel: kernel.__name__.strip("_"),
)
def test_an_inverted_merge_arm_costs_what_a_plain_one_does(
    inverted: Callable[..., bool], plain: Callable[..., bool]
) -> None:
    # A flag every reader inverts lands inverted, so it reaches the merged register as written, not through a copy.
    options = dataclasses.replace(_options(fma=False), ifconv_max_ops=0)
    results = [holoso.synthesize(fn, options, name=fn.__name__.strip("_")) for fn in (inverted, plain)]
    assert results[0].latency == results[1].latency
    lirs = [
        build_lir(lower_to_mir(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), fn.__name__)
        for fn in (inverted, plain)
    ]
    assert lirs[0].bool_register_count == lirs[1].bool_register_count
    model = results[0].numerical_model.elaborate()
    for vector in ((True, 1.0, 2.0, 0.0, 0.0), (False, 0.0, 0.0, 2.0, 1.0), (True, 2.0, 2.0, 1.0, 3.0)):
        assert bool(model.run(*vector)[0]) == inverted(*vector)


def _mixed_spelling(x: float, z: float) -> tuple[float, float]:
    return 5.0 * z, (x + 5.0 * z) - x


def test_a_product_the_source_wrote_and_one_an_answer_mints_are_one_node() -> None:
    # Without a canonical operand order the answer's product and the written `5.0 * z` would be two nodes.
    assert _mnemonics(_mixed_spelling, _options(fma=False)) == collections.Counter({"fmul": 1})
    assert _run(_mixed_spelling, _options(fma=False), "mixed_spelling", 4.0, 3.0) == (15.0, 15.0)


def _answered_as_a_number(x: float, y: float) -> tuple[float, float]:
    base = 3.0 * x + 5.0 * y
    doubled = 6.0 * x + 10.0 * y
    return doubled - 2.0 * base, 9.0 * x + 15.0 * y  # the first cancels to zero, the second to a scaling


def test_a_sum_answered_as_a_number_reads_nothing() -> None:
    # A number is computed from nothing, so the sums the cancelled one read die with it.
    assert _mnemonics(_answered_as_a_number, _options(fma=False)) == collections.Counter({"fmul": 2, "fadd": 1})
    assert _run(_answered_as_a_number, _options(fma=False), "answered_number", 4.0, 3.0) == (0.0, 81.0)


def _cancels_around_another_sum(x: float, y: float, z: float) -> tuple[float, float]:
    k = 3.0 * x + 6.0 * y
    s2 = 4.0 * x + 8.0 * y
    s1 = (k + z) - k  # cancels to `z`, taking `k`'s only reader with it
    return s1, s2


def test_a_sum_whose_terms_cancel_is_answered_wherever_it_stands() -> None:
    # Two collapses in one block, the second reading a value the first retires.
    assert _mnemonics(_cancels_around_another_sum, _options(fma=False)) == collections.Counter(
        {"fmul_ilog2": 2, "fadd": 1}
    )
    assert _run(_cancels_around_another_sum, _options(fma=False), "cancels_around", 4.0, 3.0, 2.0) == (2.0, 40.0)


def _through_a_free_answer(x: float, y: float, z: float) -> tuple[float, float, float]:
    freed = (x + z) - x  # answers `z` itself, so nothing is left to retire
    survivor = 5.0 * y  # read twice, so it cannot be what pays
    keeper = 3.0 * z + 15.0 * y
    adopter = freed + survivor  # would adopt `keeper` at 1/3, crediting a value that costs nothing
    return keeper, adopter, survivor


def test_an_answer_reads_the_value_another_answer_left() -> None:
    # A collapse whose operand is itself an answered sum reads the answer, not the addition it replaced.
    assert _mnemonics(_through_a_free_answer, _options(fma=False)) == collections.Counter({"fmul": 3, "fadd": 2})
    assert _run(_through_a_free_answer, _options(fma=False), "through_free", 2.0, 3.0, 4.0) == (57.0, 19.0, 15.0)


def _summed_through_a_merge(x: float, y: float, c: bool) -> float:
    if c:
        r = (x + y) - y  # answered as `x`, so the arm's addition goes and the merge takes `x` directly
    else:
        r = y / x
    return r


def test_a_merge_carries_the_arm_it_reads() -> None:
    # Liveness reaches through a merge to what an answered arm reads, or the arm's addition would stand.
    options = dataclasses.replace(_options(fma=False), ifconv_max_ops=0)  # keep the branch, so the merge is a phi
    mir = lower_to_mir(lower(_summed_through_a_merge, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options))
    assert any(isinstance(node, MirPhi) for node in mir.nodes.values()), "the premise: the merge is a phi"
    assert _mnemonics(_summed_through_a_merge, options) == collections.Counter({"fdivsqrt": 1})
    model = holoso.synthesize(_summed_through_a_merge, options, name="merged_arm").numerical_model.elaborate()
    for c in (True, False):
        assert float(model.run(2.0, 3.0, c)[0]) == _summed_through_a_merge(2.0, 3.0, c), f"c={c}"


def _summed_once_the_merge_folds(x: float, c: bool) -> float:
    s = x + 1e-20 * x
    if c:
        t = s
    else:
        t = x + 1e-20 * x
    return t - x


def test_a_sum_is_answered_over_the_settled_graph() -> None:
    # The arms intern into one only after if-conversion and the merge folds only in the round after that. An answer
    # taken before it folds rounds `s` to `x` alone, and the difference then cancels to nothing where the settled sum
    # still carries `1e-20 * x`.
    counts = _mnemonics(_summed_once_the_merge_folds, _options(fma=False))
    assert counts["fmul"] == 1 and counts["fadd"] == 0
    for c in (True, False):
        (out,) = _run(_summed_once_the_merge_folds, _options(fma=False), "settled_sum", 3.0, c)
        assert out == pytest.approx(3e-20, rel=1e-4, abs=0), f"c={c}"


def test_a_sign_operand_is_not_credited_as_retired() -> None:
    # A negation is a sideband, not an operator, so dropping its last use retires nothing. Counting it would buy
    # one adder for a multiplier and an inexact third -- the trade the rule refuses.
    def kernel(a: float, b: float) -> tuple[float, float, float, float]:
        t = 3.0 * a
        s = 5.0 * b
        return -9.0 * a + 15.0 * b, -t + s, t, s

    counts = _mnemonics(kernel, _options(fma=False))
    assert counts["fmul"] == 4 and counts["fadd"] == 2


_WIDE = Options(
    operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul(), fmul_ilog2=lean.fmul_ilog2()),
    ffmt=FloatFormat(12, 36),
    wmultiplier=18,
)
"""
A format whose exponent span far outreaches the host's, so a coefficient the host cannot name is one the
DATAPATH still holds -- which is what makes declining the collapse the correct answer rather than a refusal.
"""


def test_a_collapse_declines_a_coefficient_the_host_cannot_name() -> None:
    # `3 * 2**-1100` underflows `float(Fraction)` to zero; `b + b` beside it is an exact power of two.
    def kernel(x: float) -> float:
        a = x * 2.0**-1000
        b = a * 2.0**-100
        return b + b + b

    assert _mnemonics(kernel, _WIDE) == collections.Counter({"fmul_ilog2": 2, "fadd": 1})
    model = holoso.synthesize(kernel, _WIDE, name="underflowed_collapse").numerical_model.elaborate()
    assert float(model.run(2.0**1000)[0]) == kernel(2.0**1000)


def test_a_collapse_declines_a_subnormal_coefficient() -> None:
    # `3 * 2**-1059` survives `float(Fraction)` as a subnormal, which names no scaling.
    def kernel(x: float) -> float:
        a = x * 2.0**-1000
        b = a * 2.0**-59
        return b + b + b

    assert _mnemonics(kernel, _WIDE) == collections.Counter({"fmul_ilog2": 2, "fadd": 1})
    model = holoso.synthesize(kernel, _WIDE, name="subnormal_collapse").numerical_model.elaborate()
    assert float(model.run(2.0**1000)[0]) == 3.0 * 2.0**-59


def test_a_power_of_two_answer_needs_no_host_float() -> None:
    # `2**1201` names no host float but an exponent needs none, so the sum is one scaler emitted in its final shape.
    def kernel(x: float) -> float:
        a = x * 2.0**600
        b = a * 2.0**600
        return b + b

    assert _mnemonics(kernel, _WIDE) == collections.Counter({"fmul_ilog2": 1})
    model = holoso.synthesize(kernel, _WIDE, name="exact_exponent").numerical_model.elaborate()
    assert float(model.run(2.0**-1000)[0]) == 2.0**201


def test_a_sum_that_cancels_to_a_number_no_host_float_names_stands() -> None:
    # A number the machine must hold has to be a host float, so the cancelled sum keeps its addition; `a` is an
    # output so the scalings are not factored out first.
    def kernel(x: float) -> tuple[float, float]:
        a = (x + 2.0**600) * 2.0**600
        b = x * 2.0**600
        return a, a - b

    assert _mnemonics(kernel, _WIDE)["fadd"] == 2
    model = holoso.synthesize(kernel, _WIDE, name="huge_constant_stands").numerical_model.elaborate()
    scaled, got = model.run(0.0)
    assert isinstance(got, FloatValue) and got == scaled
    fmt = _WIDE.ffmt
    assert got.bits == fmt.encode(2.0**600).bits + (
        600 << (fmt.wman - 1)
    ), "2**1200: the exponent field of 2**600 stepped"


def _collapse_retires_nothing(x: float) -> tuple[float, float]:
    scaled = 3.0 * x
    return scaled, scaled + scaled


def test_a_collapse_is_taken_whether_or_not_it_retires_anything() -> None:
    # Every collapse replaces an addition with at most one operation, so nothing is priced: `{x: 6}` is a multiply.
    counts = _mnemonics(_collapse_retires_nothing, _options(fma=False))
    assert counts["fadd"] == 0 and counts["fmul"] == 2


def test_a_collapse_asks_for_the_operator_its_answer_needs() -> None:
    # A sum selects its operator as a written product does: `{x: 2}` the scaler, `{x: 3}` the multiplier.
    def doubled(x: float) -> float:
        return x + x

    def tripled(x: float) -> float:
        return x + x + x

    def five_minus_two(x: float) -> float:
        return 5.0 * x - 2.0 * x

    assert _mnemonics(doubled, _options(fma=False)) == collections.Counter({"fmul_ilog2": 1})
    assert _mnemonics(tripled, _options(fma=False)) == collections.Counter({"fmul": 1})
    assert _run(doubled, _options(fma=False), "doubled", 1.25) == (2.5,)
    assert _run(tripled, _options(fma=False), "tripled", 1.25) == (3.75,)
    assert _mnemonics(five_minus_two, _options(fma=True)) == collections.Counter({"fmul": 1})
    assert _run(five_minus_two, _options(fma=True), "five_minus_two", 2.0) == (6.0,)


def test_twin_products_of_opposite_sign_share_one_multiply() -> None:
    # `x*3.0` and `x*-3.0` are one node read through a sideband.
    def kernel(x: float) -> tuple[float, float]:
        return x * 3.0, x * -3.0

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1})
    assert _run(kernel, _options(fma=False), "twins", 2.0) == (6.0, -6.0)


def test_a_difference_of_equal_scalings_is_one_scaling_of_the_difference() -> None:
    # A reader stopping at the subtraction's negation would leave two multiplies.
    def kernel(x: float, y: float) -> float:
        return 3.0 * x - 3.0 * y

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1, "fadd": 1})
    assert _run(kernel, _options(fma=False), "scaled_difference", 2.0, 0.5) == (4.5,)


def test_a_negative_scaling_composes_through_its_sign_before_it_is_factored() -> None:
    # The factoring reads through the negation `t*-2.0` composes into.
    def kernel(x: float, y: float) -> float:
        t = x * 1.5
        return t * -2.0 + 3.0 * y

    assert _mnemonics(kernel, _options(fma=False)) == collections.Counter({"fmul": 1, "fadd": 1})
    assert _run(kernel, _options(fma=False), "composed_negative", 2.0, 1.0) == (-3.0,)


def test_a_written_subnormal_literal_keeps_its_magnitude() -> None:
    # A subnormal the kernel wrote is kept, carried as a significand and an exponent under its peeled sign.
    def kernel(x: float) -> float:
        return x * -3e-310

    fmt = FloatFormat(11, 36)
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul(), fmul_ilog2=lean.fmul_ilog2()),
        ffmt=fmt,
        wmultiplier=18,
    )
    assert _mnemonics(kernel, options) == collections.Counter({"fmul": 1, "fmul_ilog2": 1})
    (got,) = _run(kernel, options, "subnormal_literal", 1e300)
    assert within(got, -3e-10, *default_tolerance(fmt, 2, magnitude=3e-10))


def test_a_fused_product_by_a_written_subnormal_literal_peels_its_sign_too() -> None:
    # The machine holds the positive significand, as for the written product by the same literal.
    def kernel(x: float, c: float) -> float:
        return math.fma(x, -3e-310, c)

    fmt = FloatFormat(11, 36)
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), ffma=lean.ffma(), fmul_ilog2=lean.fmul_ilog2()),
        ffmt=fmt,
        wmultiplier=18,
    )
    assert _mnemonics(kernel, options) == collections.Counter({"ffma": 1, "fmul_ilog2": 1})
    (got,) = _run(kernel, options, "fused_subnormal_literal", 1e300, 1.0)
    assert within(got, 1.0 - 3e-10, *default_tolerance(fmt, 2, magnitude=1.0))
    (got,) = _run(kernel, options, "fused_subnormal_literal", 1e300, 0.0)
    assert within(got, -3e-10, *default_tolerance(fmt, 2, magnitude=3e-10))


def test_composition_stops_where_the_composed_coefficient_is_unnameable() -> None:
    # The reader stops where composing fails and the exponent beneath is the base; both pairs still factor to one.
    def kernel(x: float, y: float) -> float:
        b = (x * 2.0**600) * 2.0**600
        d = (y * 2.0**600) * 2.0**600
        return b * 3.0 + d * 3.0

    assert _mnemonics(kernel, _WIDE) == collections.Counter({"fmul": 1, "fmul_ilog2": 1, "fadd": 1})
    assert _run(kernel, _WIDE, "unnameable_composition", 2.0**-1000, 2.0**-1000) == (6.0 * 2.0**200,)


def _shared_inner_scaling(x: float, y: float) -> tuple[float, float]:
    p = x * 3.0
    return p, p * 2.0 + y * 2.0


def test_a_scaling_composes_down_to_the_layer_another_consumer_wants() -> None:
    # `p` is read twice, so the outer scaling composes onto it and stops: factoring the pair still costs one multiply.
    assert _mnemonics(_shared_inner_scaling, _options(fma=False)) == collections.Counter(
        {"fmul": 1, "fmul_ilog2": 1, "fadd": 1}
    )
    assert _run(_shared_inner_scaling, _options(fma=False), "shared_inner", 2.0, 5.0) == (6.0, 22.0)
