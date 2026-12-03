"""
The float inline primitives and the sign conditioner in fabric: each one's own Verilog spliced into a combinational
harness, over every operand spelling the emitter produces, scored against an independent Python bit formula.

A kernel's float lives in the low WFLT bits of a wide register, which an integer format can make wider (`wx` below), so
the operand reaches an expression as a plain net, as the narrowed view of a wider one, or sign-conditioned out of a
wider one; a boolean operand reaches it plain, inverted or constant. Each expression is also substituted where the
emitter substitutes it -- under a folded inversion, inside a concatenation -- so that a width or precedence leak
shows. The generated transport around these expressions is test_cosim_sign's.
"""

import os
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cocotb
import pytest
from cocotb.triggers import Timer
from cocotb_tools.runner import get_runner

from holoso import FloatFormat
from holoso._backend.verilog._emit import sign_conditioned, sign_selected
from holoso._operators import (
    BoolToFloatPrimitive,
    FloatIsFinitePrimitive,
    FloatIsNegInfPrimitive,
    FloatIsPosInfPrimitive,
    FloatSignControl,
    FloatToBoolPrimitive,
    InlinePrimitive,
)

from .hdl_common import REPO_ROOT, SIMULATORS, build_args, get_seed

TOPLEVEL = "holoso_float_inline_tb"

_FORMATS = (FloatFormat(4, 6), FloatFormat(8, 24), FloatFormat(8, 36))

EXHAUSTIVE_WIDTH_LIMIT = 10
"""At and below this width every float pattern is driven, so the sweep proves the expressions there."""

_GAP = 7
"""The bits by which `wx` is wider than the float it holds."""

_SENTINEL = (4, 0b1011)
"""A known field concatenated above a float result, which a result wider than WFLT would displace."""

_CONTROLS = tuple(FloatSignControl(code) for code in range(1 << len(FloatSignControl)))


@dataclass(frozen=True, slots=True)
class _Drive:
    value: int
    flag: bool
    control: FloatSignControl


@dataclass(frozen=True, slots=True)
class _Case:
    port: str
    width: int
    expression: str
    expected: Callable[[_Drive], int]


def _sign(fmt: FloatFormat, value: int, control: FloatSignControl) -> int:
    top = fmt.wfull - 1
    negative = (bool(value >> top & 1) and FloatSignControl.ABSOLUTE not in control) != (
        FloatSignControl.NEGATE in control
    )
    return (value & ((1 << top) - 1)) | (int(negative) << top)


def _oracle(fmt: FloatFormat, primitive: InlinePrimitive, value: int, flag: bool) -> int:
    """The independent formulas, from the field layout alone: sign, then WEXP exponent bits, then the fraction."""
    exponent = ((1 << fmt.wexp) - 1) << (fmt.wman - 1)
    sign = 1 << (fmt.wfull - 1)
    match primitive:
        case FloatToBoolPrimitive():
            return int(value & exponent != 0)
        case FloatIsFinitePrimitive():
            return int(value & exponent != exponent)
        case FloatIsPosInfPrimitive():
            return int(value & (sign | exponent) == exponent)
        case FloatIsNegInfPrimitive():
            return int(value & (sign | exponent) == sign | exponent)
        case BoolToFloatPrimitive():
            return (((1 << (fmt.wexp - 1)) - 1) << (fmt.wman - 1)) if flag else 0
    assert False, primitive


def _cases(fmt: FloatFormat) -> list[_Case]:
    width = fmt.wfull
    cases: list[_Case] = []

    def add(name: str, expression: str, result_width: int, expected: Callable[[_Drive], int]) -> None:
        """The expression, and the same expression where the emitter may substitute it."""
        index = len(cases)
        cases.append(_Case(f"y{index}_{name}", result_width, expression, expected))
        if result_width == 1:
            cases.append(_Case(f"i{index}_{name}", 1, f"~({expression})", lambda drive: 1 - expected(drive)))
        else:
            high, field = _SENTINEL
            sentinel = f"{high}'b{field:0{high}b}"
            cases.append(
                _Case(
                    f"c{index}_{name}",
                    high + result_width,
                    f"{{{sentinel}, {expression}}}",
                    lambda drive: (field << result_width) | expected(drive),
                )
            )

    classifiers: list[InlinePrimitive] = [
        FloatToBoolPrimitive(fmt),
        FloatIsFinitePrimitive(fmt),
        FloatIsPosInfPrimitive(fmt),
        FloatIsNegInfPrimitive(fmt),
    ]
    for primitive in classifiers:
        name = type(primitive).__name__
        for operand in ("x", "wx[WFLT-1:0]"):
            add(name, primitive.verilog_expr(operand), 1, _classified(fmt, primitive, None))
        if primitive.unconditioned_operands:
            continue  # its operand's sign is erased before it is read, so no conditioned spelling reaches it
        for control in _CONTROLS[1:]:
            expression = primitive.verilog_expr(sign_conditioned("wx", control))
            add(f"{name}_{control.value}", expression, 1, _classified(fmt, primitive, control))

    cast = BoolToFloatPrimitive(fmt)
    for operand, flag in (("b", None), ("~b", None), ("1'b0", False), ("1'b1", True)):
        add(type(cast).__name__, cast.verilog_expr(operand), width, _cast(fmt, cast, operand == "~b", flag))

    for net in ("x", "wx"):
        for control in _CONTROLS[1:]:
            add(f"sign_{net}_{control.value}", sign_conditioned(net, control), width, _signed(fmt, control))
    # The microcode field selects the conditioner per firing, so the harness drives it with each control's code. It
    # reads an operator's operand net, which is as wide as the float.
    negate, absolute = (_flag_port(flag) for flag in (FloatSignControl.NEGATE, FloatSignControl.ABSOLUTE))
    add("sign_field", sign_selected("x", negate, absolute), width, lambda d: _sign(fmt, d.value, d.control))
    return cases


def _signed(fmt: FloatFormat, control: FloatSignControl) -> Callable[[_Drive], int]:
    return lambda drive: _sign(fmt, drive.value, control)


def _classified(
    fmt: FloatFormat, primitive: InlinePrimitive, control: FloatSignControl | None
) -> Callable[[_Drive], int]:
    def expected(drive: _Drive) -> int:
        value = drive.value if control is None else _sign(fmt, drive.value, control)
        return _oracle(fmt, primitive, value, drive.flag)

    return expected


def _cast(fmt: FloatFormat, cast: InlinePrimitive, inverted: bool, constant: bool | None) -> Callable[[_Drive], int]:
    def expected(drive: _Drive) -> int:
        return _oracle(fmt, cast, 0, drive.flag != inverted if constant is None else constant)

    return expected


def _flag_port(flag: FloatSignControl) -> str:
    assert flag.name is not None
    return f"op_{flag.name.lower()}"


def _harness(fmt: FloatFormat, cases: list[_Case]) -> str:
    width = fmt.wfull
    ports = [
        f"    input  wire [{width - 1}:0] x,",
        f"    input  wire [{width + _GAP - 1}:0] wx,",
        "    input  wire  b,",
        *(f"    input  wire  {_flag_port(flag)}," for flag in FloatSignControl),
    ]
    assigns = []
    for case in cases:
        declaration = f"[{case.width - 1}:0] " if case.width > 1 else " "
        ports.append(f"    output wire {declaration}{case.port},")
        assigns.append(f"    assign {case.port} = {case.expression};")
    ports[-1] = ports[-1].rstrip(",")
    return "\n".join(
        [
            "`default_nettype none",
            "",
            f"module {TOPLEVEL} (",
            *ports,
            ");",
            f"    localparam WFLT = {width};",
            *assigns,
            "endmodule",
            "",
            "`default_nettype wire",
            "",
        ]
    )


def _values(fmt: FloatFormat, rng: random.Random) -> list[int]:
    """
    Every pattern of a narrow format; of a wide one, each exponent bit set alone and cleared alone and the exponent
    empty and full, under both signs and fractions from empty to full -- among them the noncanonical infinities and
    zeros, which a classifier must still classify, and the negative zero, which sign conditioning produces -- and
    uniformly random patterns.
    """
    width = fmt.wfull
    if width <= EXHAUSTIVE_WIDTH_LIMIT:
        return list(range(1 << width))
    unit = 1 << (fmt.wman - 1)
    field = ((1 << fmt.wexp) - 1) * unit
    exponents = (
        {0, field} | {unit << bit for bit in range(fmt.wexp)} | {field & ~(unit << bit) for bit in range(fmt.wexp)}
    )
    fractions = {0, 1, unit - 1, unit >> 1, (unit - 1) & 0x5555_5555_5555_5555}
    values = {
        sign | exponent | fraction for sign in (0, 1 << (width - 1)) for exponent in exponents for fraction in fractions
    }
    values.update(rng.getrandbits(width) for _ in range(256))
    return sorted(values)


def _padding(index: int, value: int, fmt: FloatFormat, rng: random.Random) -> int:
    """The bits of `wx` above the float: the float's sign bit inverted, all ones, all zeros, or random, in turn."""
    sign = (value >> (fmt.wfull - 1)) & 1
    return [((1 << _GAP) - 1) * (1 - sign), (1 << _GAP) - 1, 0, rng.getrandbits(_GAP)][index % 4]


@cocotb.test()
async def holoso_float_inline_cocotb(dut: Any) -> None:
    wexp, wman = (int(part) for part in os.environ["HOLOSO_FLOAT_INLINE_FMT"].split(","))
    fmt = FloatFormat(wexp, wman)
    cases = _cases(fmt)
    rng = random.Random(get_seed())
    for index, value in enumerate(_values(fmt, rng)):
        flag = bool(index & 1)
        dut.x.value = value
        dut.wx.value = (_padding(index, value, fmt, rng) << fmt.wfull) | value
        dut.b.value = int(flag)
        for control in _CONTROLS:
            for sign_flag in FloatSignControl:
                getattr(dut, _flag_port(sign_flag)).value = int(sign_flag in control)
            await Timer(1, unit="ns")
            drive = _Drive(value, flag, control)
            for case in cases:
                actual = int(getattr(dut, case.port).value)
                want = case.expected(drive)
                assert actual == want, f"{case.port} {fmt} x={value:#x} b={flag} {control}: {actual:#x}"


@pytest.mark.parametrize("fmt", _FORMATS, ids=lambda fmt: f"e{fmt.wexp}m{fmt.wman}")
@pytest.mark.parametrize("sim", SIMULATORS)
def test_holoso_float_inline(sim: str, fmt: FloatFormat) -> None:
    label = f"e{fmt.wexp}m{fmt.wman}"
    generated = REPO_ROOT / "build" / "cocotb" / "float_inline" / f"{TOPLEVEL}_{sim}_{label}.v"
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(_harness(fmt, _cases(fmt)), encoding="utf-8")
    runner = get_runner(sim)
    build_dir = REPO_ROOT / "build" / "cocotb" / sim / f"float_inline_{label}"
    runner.build(
        sources=[generated],
        hdl_toplevel=TOPLEVEL,
        build_args=build_args(sim),
        build_dir=build_dir,
        clean=True,
        timescale=("1ns", "1ps"),
    )
    runner.test(
        hdl_toplevel=TOPLEVEL,
        test_module="tests.hdl.test_float_inline",
        test_dir=REPO_ROOT,
        build_dir=build_dir,
        extra_env={"HOLOSO_FLOAT_INLINE_FMT": f"{fmt.wexp},{fmt.wman}"},
        results_xml=str(build_dir / "results.xml"),
    )
