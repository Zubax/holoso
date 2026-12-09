"""
The integer operators through the public API: every sweep synthesizes a kernel on the machine word it names -- a
float-free kernel's word is `wint_min` -- and reads that word back off the configuration table heading each operator's
module, so a sweep cannot silently run on another width or around the operator it means to drive. The numerical model
is scored against an independent fixed-width oracle (`tests/hdl/hdl_integer_oracle.py`) and CPython's relations; the
operators' timing and knobs are read off the same tables.

What the sweeps do NOT check is the hardware: `tests/test_rtl.py` scores each block's RTL against its `evaluate`, the
kernel cosimulations drive the connections the emitter makes, and `tests/hdl/test_int_inline.py` the inline
expressions, where a wide-bank expression that lost its sign extension would fail while every assertion here passed.
A few contracts with no public spelling stay white-box at the bottom.
"""

import functools
import math
from collections.abc import Callable
from dataclasses import fields
from typing import get_args, get_type_hints

import pytest

import holoso
from holoso import (
    BoolType,
    FFromIntOptions,
    FloatFormat,
    FloatType,
    FloatValue,
    IAbssOptions,
    IAddsOptions,
    IDivsOptions,
    IMulsOptions,
    IntFormat,
    IntType,
    IntValue,
    IPopcntOptions,
    IShftOptions,
    OperatorOptions,
    Options,
)
from holoso._operators import HardwareOperator
from holoso._operators._common import BaseOperatorOptions
from holoso._operators._int import (
    IAbsOperator,
    IAddOperator,
    IDivOperator,
    IMulOperator,
    IPopcntOperator,
    IShftOperator,
)

from ._modelref import build_ops, instantiated_modules
from ._public import instance_count, knob_table
from .hdl.hdl_integer_oracle import (
    expected_iadds_add,
    expected_iadds_sub,
    expected_idivs,
    expected_imuls,
    expected_unary,
    ishl,
    ishr,
    signed,
)
from . import _options as lean

EXHAUSTIVE_WIDTHS = (2, 3, 4, 5, 6)
PRODUCTION_WIDTHS = (24, 33, 44)
POOLED = ("iadds", "imuls", "idivs", "iabss", "ishft", "ipopcnt")


def every_operator(
    a: int, b: int, c: bool
) -> tuple[
    int, int, bool, bool, bool, bool, bool, bool, int, int, int, int, int, int, int, int, int, int, int, bool, int
]:
    return (
        a + b,
        a - b,
        a > b,
        a == b,
        a < b,
        a >= b,
        a != b,
        a <= b,
        a * b,
        a // b,
        a % b,
        abs(a),
        a.bit_count(),
        a << b,
        a >> b,
        a & b,
        a | b,
        a ^ b,
        ~a,
        bool(a),
        int(c),
    )


def _port_types(fmt: IntFormat) -> list[IntType | BoolType]:
    word, flag = IntType(fmt), BoolType()
    return [*[word] * 2, *[flag] * 6, *[word] * 11, flag, word]


def _oracle(a: int, b: int, c: bool, width: int) -> list[int | bool]:
    """What `every_operator` answers on a word of `width` bits, from the raw bit patterns and CPython's relations."""
    mask = (1 << width) - 1
    x, y = a & mask, b & mask
    division = expected_idivs(x, y, width)
    words = [
        expected_imuls(x, y, width)["y"],
        division["quo"],
        division["rem"],
        expected_unary("iabss", x, width)["y"],
        expected_unary("ipopcnt", x, width)["y"],
        ishl(x, y, width),
        ishr(x, y, width),
        x & y,
        x | y,
        x ^ y,
        ~x & mask,
    ]
    return [
        signed(expected_iadds_add(x, y, width)["y"], width),
        signed(expected_iadds_sub(x, y, width)["y"], width),
        *(a > b, a == b, a < b, a >= b, a != b, a <= b),
        *(signed(bits, width) for bits in words),
        x != 0,
        int(c),
    ]


def _plain(values: list[FloatValue | IntValue | bool]) -> list[int | bool]:
    out: list[int | bool] = []
    for value in values:
        assert isinstance(value, IntValue | bool)
        out.append(value if isinstance(value, bool) else int(value))
    return out


@functools.cache
def _every_operator_on(width: int) -> holoso.SynthesisResult:
    options = Options(operator=OperatorOptions(), wint_min=width, wmultiplier=lean.WMULTIPLIER)
    result = holoso.synthesize(every_operator, options, name="every_operator")
    verilog = result.verilog_output.verilog
    assert result.int_format == IntFormat(width)
    assert [port.scalar_type for port in result.output_ports] == _port_types(IntFormat(width))
    for operator in POOLED:
        assert instance_count(verilog, operator) == 1, operator
        assert f"wint: {width}" in knob_table(verilog, f"u_{operator}_0"), operator
    return result


@pytest.mark.parametrize("width", EXHAUSTIVE_WIDTHS)
def test_every_operator_answers_as_the_oracle_over_every_operand_pair(width: int) -> None:
    # The oracle works on the raw bit patterns, so it knows nothing of the operators' own sign convention. A bitwise
    # combination never leaves the range, so a saturating implementation would answer the rail for `~min`.
    fmt = IntFormat(width)
    model = _every_operator_on(width).numerical_model.elaborate()
    for a in range(fmt.min, fmt.max + 1):
        for b in range(fmt.min, fmt.max + 1):
            c = (a ^ b) & 1 == 1
            assert _plain(model.run(a, b, c)) == _oracle(a, b, c, width), (a, b, c)


@pytest.mark.parametrize("width", PRODUCTION_WIDTHS)
def test_edge_cases_at_the_production_widths(width: int) -> None:
    # The sweeps stop far below these, and saturation, the floor of a quotient and a shift count at or past the word
    # are where a width-dependent slip would hide.
    fmt = IntFormat(width)
    counts = [width - 2, width - 1, width, width + 1]
    corners = [fmt.min, fmt.min + 1, -7, -3, -2, -1, 0, 1, 2, 3, *counts, *(-count for count in counts), fmt.max]
    model = _every_operator_on(width).numerical_model.elaborate()
    for a in corners:
        for b in corners:
            assert _plain(model.run(a, b, a < b)) == _oracle(a, b, a < b, width), (a, b)


@pytest.mark.parametrize("width", (2, 3, *PRODUCTION_WIDTHS))
def test_closed_form_latencies(width: int) -> None:
    # The defaults register nothing at the ports, leaving every block but the divider combinational; the divider takes
    # one radix-4 step per two quotient bits, rounded up.
    verilog = _every_operator_on(width).verilog_output.verilog
    for operator in POOLED:
        latency = 1 + -(-width // 2) if operator == "idivs" else 0
        assert f"timing: Timing(latency={latency}, initiation_interval=1)" in knob_table(verilog, f"u_{operator}_0")


def product(a: int, b: int) -> int:
    return a * b


@pytest.mark.parametrize("stage_core_mul", range(5))
def test_multiplier_staging_costs_exactly_one_cycle_each(stage_core_mul: int) -> None:
    # The 33-bit word cuts into a two-by-two grid of 18-bit slices, which takes up to four product registers. Staging
    # is a timing knob, so every configuration must answer the one product.
    width = 33
    options = Options(
        operator=OperatorOptions(imuls=IMulsOptions(stage_core_mul=stage_core_mul)),
        wint_min=width,
        wmultiplier=lean.WMULTIPLIER,
    )
    result = holoso.synthesize(product, options, name="product")
    assert {
        f"wint: {width}",
        f"stage_core_mul: {stage_core_mul}",
        f"timing: Timing(latency={stage_core_mul}, initiation_interval=1)",
    } <= set(knob_table(result.verilog_output.verilog, "u_imuls_0"))
    fmt, mask = IntFormat(width), (1 << width) - 1
    model = result.numerical_model.elaborate()
    for a, b in [(fmt.min, fmt.min), (fmt.min, 1), (fmt.max, -1), (123456789, -77), (-3, 5), (fmt.max, 2)]:
        assert int(model.run(a, b)[0]) == signed(expected_imuls(a & mask, b & mask, width)["y"], width), (a, b)


@pytest.mark.parametrize("stage_core_mul", range(1, 4))
@pytest.mark.parametrize("width", EXHAUSTIVE_WIDTHS)
def test_a_staged_narrow_multiplier_answers_over_every_operand_pair(width: int, stage_core_mul: int) -> None:
    # The all-operator sweep builds its multiplier unstaged; a word within one slice still takes every staging.
    options = Options(
        operator=OperatorOptions(imuls=IMulsOptions(stage_core_mul=stage_core_mul)),
        wint_min=width,
        wmultiplier=lean.WMULTIPLIER,
    )
    result = holoso.synthesize(product, options, name="product")
    assert {f"wint: {width}", f"stage_core_mul: {stage_core_mul}"} <= set(
        knob_table(result.verilog_output.verilog, "u_imuls_0")
    )
    fmt, mask = IntFormat(width), (1 << width) - 1
    model = result.numerical_model.elaborate()
    for a in range(fmt.min, fmt.max + 1):
        for b in range(fmt.min, fmt.max + 1):
            want = signed(expected_imuls(a & mask, b & mask, width)["y"], width)
            assert int(model.run(a, b)[0]) == want, (a, b)


def test_the_multiplier_knob_reaches_the_built_machine() -> None:
    # It must arrive carrying the user's staging, the machine's integer format and the machine's multiplier width,
    # which is not the one every other test machine states.
    options = Options(operator=OperatorOptions(imuls=IMulsOptions(stage_core_mul=3)), wint_min=44, wmultiplier=27)
    configured = holoso.synthesize(product, options, name="product")
    assert {
        "wint: 44",
        "stage_core_mul: 3",
        "wmultiplier: 27",
        "timing: Timing(latency=3, initiation_interval=1)",
    } <= set(knob_table(configured.verilog_output.verilog, "u_imuls_0"))
    default = holoso.synthesize(product, Options(operator=OperatorOptions(), wmultiplier=18), name="product")
    assert {"wint: 16", "stage_core_mul: 0", "wmultiplier: 18"} <= set(
        knob_table(default.verilog_output.verilog, "u_imuls_0")
    )


def _constant_shifts(width: int) -> Callable[[int], tuple[int, ...]]:
    def constant_shifts(x: int) -> tuple[int, ...]:
        return (*[x << count for count in range(1, width)], *[x >> count for count in range(1, width)])

    return constant_shifts


@pytest.mark.parametrize("width", EXHAUSTIVE_WIDTHS)
def test_constant_shift_over_every_count_and_operand(width: int) -> None:
    # A constant count within the word is an inline shift, so no module carries the width; the word itself does.
    fmt, mask = IntFormat(width), (1 << width) - 1
    options = Options(operator=OperatorOptions(), wint_min=width, wmultiplier=lean.WMULTIPLIER)
    result = holoso.synthesize(_constant_shifts(width), options, name="constant_shifts")
    assert result.int_format == fmt and instantiated_modules(result) == set()
    assert [port.scalar_type for port in result.output_ports] == [IntType(fmt)] * (2 * (width - 1))
    counts = [*range(1, width), *range(-1, -width, -1)]  # a right shift by k is a left shift by -k
    model = result.numerical_model.elaborate()
    for x in range(fmt.min, fmt.max + 1):
        want = [signed(ishl(x & mask, count & mask, width), width) for count in counts]
        assert _plain(model.run(x)) == want, x


def conversions(x: float, i: int) -> tuple[int, int, int, int, float]:
    return round(x), math.floor(x), math.ceil(x), int(x), float(i)


@pytest.mark.parametrize("ffmt,wint", [(FloatFormat(6, 11), 17), (FloatFormat(8, 24), 44)])
def test_the_conversions_saturate_at_the_rails_and_round_trip_the_extremes(ffmt: FloatFormat, wint: int) -> None:
    # A kernel that converts keeps a float, so its word is at least as wide as the float; the narrow row takes the
    # narrow float to reach a word just past it.
    options = Options(
        operator=OperatorOptions(frint=lean.frint(), ffromint=lean.ffromint()),
        ffmt=ffmt,
        wint_min=wint,
        wmultiplier=lean.WMULTIPLIER,
    )
    result = holoso.synthesize(conversions, options, name="conversions")
    for operator in ("frint", "ffromint"):
        assert {f"fmt: {ffmt}", f"wint: {wint}"} <= set(knob_table(result.verilog_output.verilog, f"u_{operator}_0"))
    ifmt = IntFormat(wint)
    model = result.numerical_model.elaborate()

    def rounded(value: float | FloatValue) -> list[int | bool]:
        return _plain(model.run(value, 0)[:4])

    assert rounded(math.inf) == [ifmt.max] * 4, "an infinity reaches the rail, it is not an error"
    assert rounded(-math.inf) == [ifmt.min] * 4
    assert rounded(float(ifmt.max) * 4.0) == [ifmt.max] * 4
    assert rounded(float(ifmt.min) * 4.0) == [ifmt.min] * 4
    assert rounded(2.5) == [2, 2, 3, 2]
    assert rounded(-2.5) == [-2, -3, -2, -2]

    # MAX is unrepresentable once the width outgrows the mantissa, so it converts up and saturates coming back.
    for extreme in (ifmt.min, ifmt.max):
        image = model.run(0.0, extreme)[4]
        assert isinstance(image, FloatValue)
        assert rounded(image)[0] == extreme


def test_the_conversion_knobs_reach_the_built_machine() -> None:
    fmt = FloatFormat(6, 18)
    options = Options(
        operator=OperatorOptions(
            ffromint=lean.ffromint(stage_input=1, stage_core=FFromIntOptions.CoreStages.PACK),
            frint=lean.frint(stage_input=2),
        ),
        ffmt=fmt,
        wint_min=44,
        wmultiplier=18,
    )
    result = holoso.synthesize(conversions, options, name="conversions")
    verilog = result.verilog_output.verilog
    # The latency cannot tell the input stage from the output one, so every stage is read.
    assert {
        "fmt: e6m18",
        "wint: 44",
        "stage_input: 1",
        "stage_core: CoreStages.PACK",
        "stage_output: 1",
        "timing: Timing(latency=3, initiation_interval=1)",
    } <= set(knob_table(verilog, "u_ffromint_0"))
    assert {
        "fmt: e6m18",
        "wint: 44",
        "stage_input: 2",
        "stage_core: CoreStages.NONE",
        "stage_output: 1",
        "timing: Timing(latency=3, initiation_interval=1)",
    } <= set(knob_table(verilog, "u_frint_0"))
    assert [port.scalar_type for port in result.input_ports] == [FloatType(fmt), IntType(IntFormat(44))]
    assert [port.scalar_type for port in result.output_ports] == [*[IntType(IntFormat(44))] * 4, FloatType(fmt)]


# ---------------------------------------------------------------------------------------------------------------------
# White-box remnant: contracts with no public spelling.


def test_only_the_divider_reports_an_error_and_only_a_division_by_zero() -> None:
    # Saturation is the integer type's defined behavior, and the saturating operators are speculatable, so none of
    # them may raise the machine's error flag; MIN // -1 saturates the divider too, and must stay off `div0`.
    fmt = IntFormat(33)
    divider = IDivOperator.build(fmt, IDivsOptions())
    assert divider.error_ports == ("div0",)
    pairs = ((fmt.min, -1), (5, 0), (-5, 0), (0, 0), (7, 3))
    assert [divider.block.evaluate(n, d).div0 for n, d in pairs] == [False, True, True, True, False]
    for operator in (
        IAddOperator.build(fmt, IAddsOptions()),
        IMulOperator.build(fmt, IMulsOptions(), lean.WMULTIPLIER),
        IAbsOperator.build(fmt, IAbssOptions()),
        IShftOperator.build(fmt, IShftOptions()),
        IPopcntOperator.build(fmt, IPopcntOptions()),
    ):
        assert operator.error_ports == (), operator.name


def _everything_configured() -> Options:
    """Every float operator present, so the catalogue walks its whole surface."""
    return Options(
        operator=OperatorOptions(
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fdivsqrt=lean.fdivsqrt(),
            fmul_ilog2=lean.fmul_ilog2(),
            filog2=lean.filog2(),
            fcmp=lean.fcmp(),
            frint=lean.frint(),
            ffma=lean.ffma(),
            fexp2=lean.fexp2(),
            flog2=lean.flog2(),
            fcordic=lean.fcordic(),
            ffromint=lean.ffromint(),
        ),
        ffmt=FloatFormat(6, 18),
        wint_min=33,
        wmultiplier=18,
    )


def test_every_operator_is_publicly_configurable() -> None:
    # An operator the public options do not name is unreachable by configuration, and one whose knobs are not publicly
    # exported cannot be spelled at all.
    for name, annotation in get_type_hints(OperatorOptions).items():
        unwrapped = [arg for arg in get_args(annotation) if arg is not type(None)] or [annotation]
        assert len(unwrapped) == 1, name
        (knob,) = unwrapped
        assert issubclass(knob, BaseOperatorOptions) and knob is not BaseOperatorOptions
        assert getattr(holoso, knob.__name__) is knob
    options = _everything_configured()
    ops = build_ops(options, options.wint_min)
    kinds = {
        kind
        for module in (holoso._operators._float, holoso._operators._int)
        for kind in vars(module).values()
        if isinstance(kind, type) and issubclass(kind, HardwareOperator) and kind is not HardwareOperator
    }
    assert {type(getattr(ops, field.name)) for field in fields(OperatorOptions)} == kinds
    # Asking whether a machine has an operator reads the options field of that name.
    assert all(getattr(ops, field.name).name == field.name for field in fields(OperatorOptions))


def _add(a: float, b: float) -> float:
    return a + b


def test_an_operator_no_kernel_reaches_costs_no_fabric() -> None:
    options = Options(operator=OperatorOptions(fadd=lean.fadd()), ffmt=FloatFormat(6, 18), wint_min=44, wmultiplier=18)
    result = holoso.synthesize(_add, options, name="ImulUnused")
    assert instantiated_modules(result) == {"add"}, "an available operator no kernel reaches costs no fabric"
