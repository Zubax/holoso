"""
The integer selection sentinels: fabric and resource contracts that values, typed ports and the public latency cannot
see. They cannot tell one shared firing from two, an inline primitive from a module, or a conditioner fold from a
survived sign chain; the firings and landings the emitted microcode lists can, so most tests read those. The selection
table, the hand-built graphs and the declaration sweep stay on the compiler's own structures. All value coverage lives
in `test_int_synthesis`.
"""

import dataclasses
import math
import re
from collections.abc import Callable

import pytest

import holoso
from holoso import FloatFormat, OperatorOptions, Options
import holoso._operators as operators
from holoso._backend.verilog._emit import generate
from holoso._eel import lower as lower_frontend
from holoso._hir import FloatNeg, FloatRounding, Rounding, FloatToInt, FloatType as HirFloatType, HirBuilder
from holoso._lir import WideOperand
from holoso._mir import Mir, MirOperation, lower as lower_to_mir
from holoso._mir._ir import MirBuilder
from holoso._mir._interpret import MirInterpreter
from holoso._operators import (
    FILog2Primitive,
    FloatIsFinitePrimitive,
    FloatIsNegInfPrimitive,
    FloatIsPosInfPrimitive,
    FloatSignControl,
    FloatToBoolPrimitive,
    IntIdentity,
    Primitive,
)
from holoso._operators._float import FILog2Operator
from holoso._type import FloatType
from holoso._value import IntValue

from ._modelref import default_ifmt, build_lir, mir_options, hardware_name, DEFAULT_UNROLL_MAX_TRIPS
from .test_eel_calls import _min_max_of_ints
from .test_int_synthesis import (
    cross_boundary,
    divmod_pair,
    eighth,
    eighth_remainder,
    family_crossings,
    mux_and_casts,
    negated_by_product,
    negated_crossing,
    popcount_of,
    shift_pair,
    times_eight,
)
from ._public import instance_count, issues, landings
from . import _options as lean

OPTIONS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fcmp=lean.fcmp(),
        frint=lean.frint(),
        ffromint=lean.ffromint(),
    ),
    ffmt=FloatFormat(5, 11),
    wmultiplier=18,
)


def _pinned(target: Callable[..., object]) -> holoso.SynthesisResult:
    """
    A build whose allocation is read. The register allocator decides the copies that land beside the inline primitives
    and the order in which a commutative firing reads its operands, which the microcode spells, so its effort is pinned.
    """
    return holoso.synthesize(target, dataclasses.replace(OPTIONS, regalloc_effort=0), name=target.__name__)


def _select(target: Callable[..., object]) -> Mir:
    return lower_to_mir(lower_frontend(target, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(OPTIONS))


def _mnemonics(mir: Mir) -> list[str]:
    return sorted(hardware_name(node.primitive) for node in mir.nodes.values() if isinstance(node, MirOperation))


def _operations(mir: Mir, name: str) -> list[MirOperation]:
    return [
        node for node in mir.nodes.values() if isinstance(node, MirOperation) and hardware_name(node.primitive) == name
    ]


def three_relations(a: int, b: int) -> tuple[bool, bool, bool]:
    return a < b, a == b, a > b


def sign_ops(a: int, b: int) -> tuple[int, int]:
    return -a, abs(b)


def bitwise_ops(a: int, b: int) -> tuple[int, int, int, int]:
    return a & b, a | b, a ^ b, ~a


def countdown(n: int) -> int:
    steps = 0
    while n > 0:
        n = n - 3
        steps = steps + 1
    return steps


@pytest.mark.parametrize(
    "target,selected",
    [
        (divmod_pair, ["idivs", "idivs"]),
        (three_relations, ["iadds", "iadds", "iadds"]),
        (sign_ops, ["iabss", "iadds"]),
        (bitwise_ops, ["IntBwAndPrimitive", "IntBwNotPrimitive", "IntBwOrPrimitive", "IntBwXorPrimitive"]),
        (mux_and_casts, ["BoolToIntPrimitive", "IntToBoolPrimitive", "SelectPrimitive", "iadds"]),
        (_min_max_of_ints, ["SelectPrimitive", "SelectPrimitive", "iadds", "iadds", "iadds", "imuls"]),
        (family_crossings, ["ffromint", "frint"]),
        (shift_pair, ["ishft", "ishft"]),
        (countdown, ["iadds", "iadds", "iadds"]),
        (times_eight, ["imuls"]),
        (eighth, ["IntShiftConstPrimitive"]),
        (eighth_remainder, ["IntBwAndPrimitive"]),
        (negated_by_product, ["iadds"]),
        (popcount_of, ["ipopcnt"]),
        (cross_boundary, ["IntBwAndPrimitive", "ffromint", "frint"]),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_the_lowering_names_each_integer_operator_in_one_table(
    target: Callable[..., object], selected: list[str]
) -> None:
    """
    Every primitive the lowering can choose, named in one place: `-x` selects the adder because there is no
    negation module, both shift directions select the one shifter, the strength rewrites pick the inline constant shift
    and bitwise AND, and `min`/`max` become one compare-and-select pair each rather than branches. The table counts
    operations, where the microcode counts firings; and it names the inline primitives, which the microcode shows only
    as landings on allocated registers beside the allocator's copies.
    """
    assert _mnemonics(_select(target)) == selected


def test_the_quotient_and_the_remainder_share_one_divider_firing() -> None:
    """`a // b` beside `a % b` is one activation with two taps -- counted, because fusion is not automatic."""
    verilog = holoso.synthesize(divmod_pair, OPTIONS, name="divmod_pair").verilog_output.verilog
    assert issues(verilog) == [["r//r", "r%r"]]
    assert instance_count(verilog, "idivs") == 1


def strength_mix(x: int, n: int) -> tuple[int, int, int, int]:
    return x * 2, x << n, x // 5, x << 3


def test_strength_selection_keeps_the_multiplier_the_shifter_and_the_divider() -> None:
    """
    One graph holding every strength decision: a power-of-two product is a multiplication like any other (it rails
    where a shift would wrap), the runtime shift takes the shifter, the non-power-of-two quotient still pays the
    divider, and the constant count `3` is a parameter of the inline constant shift -- neither a module nor a pooled
    constant.
    """
    verilog = _pinned(strength_mix).verilog_output.verilog
    assert sorted(tap for firing in issues(verilog) for tap in firing) == ["r//c", "r<<r", "r×c"]
    assert [instance_count(verilog, operator) for operator in ("idivs", "imuls", "ishft")] == [1, 1, 1]
    (shift,) = landings(verilog)
    assert re.fullmatch(r"r\d+=r\d+<<3", shift), shift


def test_exponent_extraction_places_the_limit_cases_outside_the_finite_span() -> None:
    """
    A hand-built graph reaches the primitive directly, without the hypotenuse expansion that is its only source in a
    real kernel. The limit answers carry the weight: zero and an infinity must fall below and above every finite
    exponent, or an
    extremum taken over the answer -- which is how a scaled magnitude picks its normalizing exponent -- would need a
    special case for each of them.
    """
    fmt = OPTIONS.ffmt
    ifmt = default_ifmt(fmt)
    bias = (1 << (fmt.wexp - 1)) - 1
    builder = MirBuilder(fmt, ifmt)
    builder.block()
    builder.output(
        "exponent",
        builder.operation(
            FILog2Primitive(FILog2Operator.build(fmt, ifmt, lean.filog2())),
            [builder.input("x", FloatType(fmt))],
            [FloatSignControl.IDENTITY],
        ),
        IntIdentity(),
    )
    builder.ret()
    interpreter = MirInterpreter(builder.finish())

    def extracted(value: float) -> int:
        (answer,) = interpreter.run(fmt.encode(value))
        assert isinstance(answer, IntValue)  # the extraction crosses into the integer family
        return answer.value

    assert extracted(0.0) == -bias
    assert extracted(math.inf) == extracted(-math.inf) == bias + 1
    # The finite span's own ends included, since that is where the limit answers must not collide with a real one.
    for magnitude in (1.0, 1.5, 3.0, 0.5, 2.0 ** (1 - bias), 2.0**bias):
        assert extracted(magnitude) == extracted(-magnitude) == math.floor(math.log2(magnitude))
        assert -bias < extracted(magnitude) < bias + 1


def test_a_negated_operand_folds_onto_the_conversion() -> None:
    """
    `int(-x)` conditions the `frint` float port rather than emitting a sign primitive of its own: the one conversion
    reads its operand negated, and nothing else fires or lands.
    """
    verilog = _pinned(negated_crossing).verilog_output.verilog
    assert issues(verilog) == [["itrunc(-r)"]] and landings(verilog) == []
    assert instance_count(verilog, "frint") == 1


def test_a_sign_applied_after_the_rounding_blocks_the_absorption() -> None:
    """
    The conversion's operand conditioner applies before it rounds, so a negation applied after the rounding cannot
    move there -- `-floor(x)` is not `floor(-x)`. The front end sinks such a negation to the integer side, which
    is why the shape is built directly rather than written in Python.
    """
    builder = HirBuilder()
    builder.block()
    x = builder.input("x", HirFloatType())
    floored = builder.operation(FloatRounding(Rounding.FLOOR), [x])
    builder.output("y", builder.operation(FloatToInt(), [builder.operation(FloatNeg(), [floored])]))
    builder.ret()
    mir = lower_to_mir(builder.finish(), mir_options(OPTIONS))
    assert _mnemonics(mir) == ["frint", "frint"]
    assert len({operation.operands for operation in _operations(mir, "frint")}) == 2, "two firings, not two taps"
    interpreter = MirInterpreter(mir)
    for value in (0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.75, -3.75, 7.0, -7.0, 100.25, -100.25):
        (converted,) = interpreter.run(value)
        assert isinstance(converted, IntValue) and int(converted) == int(-math.floor(value)), value


def test_an_unconditioned_operand_keeps_the_identity_conditioner_through_lowering() -> None:
    """
    `filog2` reads the exponent field alone, so its operand is declared unconditioned: no conditioner may reach it
    and the kernel conditions its port by a constant identity, which folds away. The NEGATIVE constant is the case
    that matters -- the pool stores a float as its magnitude and folds the sign onto whoever reads it, below the
    normalization in the builder, so it is the one way a sign could reappear on a port that has none.
    """
    fmt = OPTIONS.ffmt
    ifmt = default_ifmt(fmt)
    primitive = FILog2Primitive(FILog2Operator.build(fmt, ifmt, lean.filog2()))

    for value, expected in ((3.5, 1), (-3.5, 1)):
        builder = MirBuilder(fmt, ifmt)
        builder.block()
        builder.output(
            "exponent",
            builder.operation(primitive, [builder.const(value, FloatType(fmt))], [FloatSignControl.IDENTITY]),
            IntIdentity(),
        )
        builder.ret()
        mir = builder.finish()
        assert MirInterpreter(mir).run() == [IntValue.from_int(ifmt, expected)], value

        lir = build_lir(mir, f"filog2_sign_{'neg' if value < 0 else 'pos'}")
        (firing,) = [op for block in lir.blocks for op in block.ops]
        for operand in firing.operands:
            assert isinstance(operand, WideOperand)  # a float port, so the wide bank
            assert operand.conditioner.is_identity, value
        verilog = generate(lir, {}).verilog
        for flag in ("negate", "absolute"):
            assert re.search(rf"\buc_filog2_0_a_{flag}\s*=\s*1'd0;", verilog), value


def test_a_sign_that_cannot_be_observed_costs_no_conditioner() -> None:
    """
    `bool(x)` reads the exponent alone, so the negation feeding the second call is unobservable. The two must name
    ONE operation and the emitted datapath must carry no sign conditioner at all.
    """

    def kernel(x: float) -> tuple[bool, bool]:
        return bool(x), bool(-x)

    # One landing over the operand as it is, read by both outputs, is the sentinel; `bool(x)` and `bool(-x)` agree for
    # every x, so the values below only confirm that the erasure left the answer intact.
    result = holoso.synthesize(kernel, OPTIONS, name="unobservable_sign")
    verilog = result.verilog_output.verilog
    (landing,) = landings(verilog)
    flag = re.fullmatch(r"b(\d+)=bool\(r\d+\)", landing)
    assert flag is not None, landing
    taps = dict(re.findall(r"^assign (out_\w+) = (.*);$", verilog, re.MULTILINE))
    assert taps["out_0"] == taps["out_1"] == f"bregs[{flag.group(1)}]", taps
    model = result.numerical_model.elaborate()
    for x in (2.5, -2.5, 0.0):
        assert tuple(bool(value) for value in model.run(x)) == kernel(x), x


def _declaring_classes() -> set[str]:
    """
    Read off the package's exported catalogue, NOT `__subclasses__`, which `@dataclass(slots=True)` makes unusable:
    it builds a new class object and leaves the pre-slots original registered, so every primitive appears twice.
    """
    return {
        name
        for name, value in vars(operators).items()
        if isinstance(value, type) and issubclass(value, Primitive) and value.unconditioned_operands
    }


def test_every_unconditioned_declaration_holds_over_every_result() -> None:
    """
    The compiler ERASES a sign transform on the strength of these declarations and nothing derives them, so each is
    swept directly: all four transforms must leave every result port alone. The expected set is named as well, or
    the sweep would pass vacuously the day a declaration goes missing -- and the directional classifiers, which DO
    read the sign bit, are pinned as declaring nothing.
    """
    fmt = OPTIONS.ffmt
    ifmt = default_ifmt(fmt)
    bias = (1 << (fmt.wexp - 1)) - 1
    declaring = [
        FILog2Primitive(FILog2Operator.build(fmt, ifmt, lean.filog2())),
        FloatToBoolPrimitive(fmt),
        FloatIsFinitePrimitive(fmt),
    ]
    assert all(primitive.unconditioned_operands == frozenset({0}) for primitive in declaring)
    assert FloatIsPosInfPrimitive(fmt).unconditioned_operands == frozenset()
    assert FloatIsNegInfPrimitive(fmt).unconditioned_operands == frozenset()
    # Walked rather than listed, so a fourth declaration cannot slip past this sweep: nothing else would catch it,
    # the numerical model and the RTL both reading the conditioner the compiler erased and so agreeing.
    assert _declaring_classes() == {type(primitive).__name__ for primitive in declaring}

    # Zero under a negation is the reachable NEGATIVE ZERO encoding, which is the case the weaker argument
    # ("no negative zero exists") would have missed. ZKF has no NaN, so none appears.
    magnitudes = [0.0, 1.0, 3.5, 2.0 ** (1 - bias), 2.0**bias, math.inf]
    for primitive in declaring:
        for magnitude in magnitudes:
            base = fmt.encode(magnitude)
            answers = {
                primitive.evaluate(FloatSignControl(code).apply_value(base))
                for code in range(1 << len(FloatSignControl))
            }
            assert len(answers) == 1, (type(primitive).__name__, magnitude, answers)
