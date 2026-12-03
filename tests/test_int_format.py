"""
The native integer format: the arithmetic surface and the plumbing from `Options` down into the emitted RTL. The
format sizes the shared wide register bank (the `WINT` localparam), pinned here from the public entry point down to the
Verilog backend; the operators the lowering selects for it are covered by `test_int_operators` and
`test_int_selection`.
"""

import dataclasses
from collections.abc import Callable
import re

import pytest

import holoso
from holoso import FloatFormat, IntFormat, Options
from holoso._value import IntValue

from ._modelref import default_options, instantiated_modules
from . import _options as lean

FMT = FloatFormat(6, 18)


@pytest.mark.parametrize("width", (2, 3, 8, 33, 64))
def test_range_round_trip_and_saturation(width: int) -> None:
    fmt = IntFormat(width)
    assert (fmt.min, fmt.max) == (-(2 ** (width - 1)), 2 ** (width - 1) - 1)
    assert fmt.fits(fmt.min) and fmt.fits(fmt.max)
    assert not fmt.fits(fmt.min - 1) and not fmt.fits(fmt.max + 1)

    for value in (fmt.min, fmt.min + 1, -1, 0, 1, fmt.max - 1, fmt.max):
        assert fmt.decode(fmt.encode(value)) == value
        assert fmt.saturate(value) == value

    assert fmt.encode(0) == 0
    assert fmt.encode(-1) == (1 << width) - 1
    assert fmt.encode(fmt.min) == 1 << (width - 1)  # the sign bit alone
    assert fmt.encode(fmt.max) == (1 << (width - 1)) - 1

    assert fmt.saturate(fmt.min - 1) == fmt.min
    assert fmt.saturate(fmt.max + 1) == fmt.max
    assert fmt.saturate(10**30) == fmt.max
    assert fmt.saturate(-(10**30)) == fmt.min

    assert str(fmt) == f"int{width}"


def _add(a: float, b: float) -> float:
    return a + b


def _increment(n: int) -> int:
    return n + 1


def _both(a: float, n: int) -> tuple[float, int]:
    return a + 1.0, n + 1


def _flags(a: bool, b: bool) -> tuple[bool, bool]:
    return a and b, a or b


def _word_of(kernel: Callable[..., object], options: Options, name: str) -> tuple[IntFormat, str]:
    result = holoso.synthesize(kernel, options, name=name)
    return result.int_format, result.verilog_output.verilog


@pytest.mark.parametrize("wint_min,width", ((2, 24), (16, 24), (33, 33), (44, 44)))
def test_a_float_carrying_kernel_takes_the_wider_of_the_two(wint_min: int, width: int) -> None:
    options = dataclasses.replace(default_options(FMT), wint_min=wint_min)
    assert _word_of(_add, options, "WintFloat")[0] == IntFormat(width)
    assert _word_of(_both, options, "WintMixed")[0] == IntFormat(width)


@pytest.mark.parametrize("wint_min", (2, 16, 17, 33))
def test_a_kernel_carrying_no_float_answers_to_the_floor_alone(wint_min: int) -> None:
    """The float format sizes nothing where the kernel instantiates none of it, however wide it is configured."""
    for ffmt in (FMT, FloatFormat(8, 36)):
        options = dataclasses.replace(default_options(ffmt), wint_min=wint_min)
        assert _word_of(_increment, options, "WintInt")[0] == IntFormat(wint_min), ffmt
        assert _word_of(_flags, options, "WintBool")[0] == IntFormat(wint_min), ffmt


class _UnreadFloatState:
    def __init__(self) -> None:
        self._f = 0.0

    def step(self, n: int) -> int:
        self._f = float(n)
        return n * 2


def test_a_float_only_an_unread_slot_holds_sizes_nothing() -> None:
    """An unread slot is dead code, so its float family is as absent as any other dead float's."""
    options = dataclasses.replace(default_options(FloatFormat(8, 36)), wint_min=16)
    result = holoso.synthesize(_UnreadFloatState().step, options, name="UnreadFloatSlot")
    assert result.int_format == IntFormat(16)
    (out,) = result.numerical_model.elaborate().run(20000)
    assert isinstance(out, IntValue) and int(out) == 32767


def test_the_machine_word_sizes_the_wide_register_bank_in_the_rtl() -> None:
    # The end-to-end pin: driven through the public entry point, so a build that dropped the derivation anywhere
    # between here and the Verilog backend -- or substituted a plausible-but-wrong width -- fails right here.
    options = dataclasses.replace(default_options(FMT), wint_min=33)
    for kernel, name, width in ((_add, "WintProbe", 33), (_increment, "WintProbeInt", 33)):
        word, verilog = _word_of(kernel, options, name)
        (wint,) = re.findall(r"^localparam\s+WINT\s*=\s*(\d+);", verilog, re.MULTILINE)
        (wreg,) = re.findall(r"^localparam\s+WREG\s*=\s*(\d+);", verilog, re.MULTILINE)
        assert word == IntFormat(width) and int(wint) == width and int(wreg) == width
        assert re.search(r"reg\s+\[WREG-1:0\]\s+regs\b", verilog)
        (wflt,) = re.findall(r"^localparam\s+WFLT\s*=\s*(\d+);", verilog, re.MULTILINE)
        assert int(wflt) == FMT.wfull


def test_a_boolean_only_kernel_allocates_no_wide_register() -> None:
    """Its word is inert -- nothing wide is stored -- which is why the floor may answer for it unexamined."""
    verilog = _word_of(_flags, default_options(FMT), "BoolOnlyBank")[1]
    assert not re.search(r"reg\s+\[WREG-1:0\]\s+regs\b", verilog)


def _shift_past_the_narrow_word(x: int) -> int:
    return x << 20  # survives a 24-bit word and truncates to zero under a 16-bit one


def _float_arm_behind_a_shift(x: int, y: int) -> int:
    """Oscillates: the word that erases the float arm is the one whose own graph then keeps it."""
    q = (x << 24) // (y << 16)
    if q == 0:
        return 1
    return int(float(x) / float(y))


def _zero_div_behind_a_shift(a: int) -> int:
    """Refused at a 24-bit word, accepted at 16: the narrower word erases the arm the wider one convicts."""
    z = a - a
    if (a << 20) != 0:
        return 7 // z
    return 0


class _OversizedReset:
    def __init__(self) -> None:
        self.acc = 100_000

    def step(self, x: int) -> int:
        self.acc = self.acc + x
        return self.acc


def test_the_second_derivation_reshapes_the_graph_under_the_word_it_settled_on() -> None:
    """
    The word is an INPUT to the graph that answers it, so settling on a narrower one obliges a re-derivation. A
    machine sized in one pass would emit a shifter its own word cannot express.
    """
    options = dataclasses.replace(default_options(FMT), wint_min=16)  # the count lies inside [16, 24)
    result = holoso.synthesize(_shift_past_the_narrow_word, options, name="ShiftFoldsLate")
    assert result.int_format == IntFormat(16)
    assert "ishft" not in instantiated_modules(result), "the count is past the settled word, so it folded"
    (out,) = result.numerical_model.elaborate().run(3)
    assert isinstance(out, IntValue) and int(out) == 0


def test_a_narrowing_that_does_not_settle_keeps_the_widest_word() -> None:
    """No fixpoint need exist, so the loop is bounded and falls back rather than failing on a legal kernel."""
    operator = dataclasses.replace(default_options(FMT).operator, ffromint=lean.ffromint(), frint=lean.frint())
    options = dataclasses.replace(default_options(FMT), operator=operator, wint_min=16)
    result = holoso.synthesize(_float_arm_behind_a_shift, options, name="Oscillates")
    assert result.int_format == IntFormat(24), "the widest word every family fits stands where narrowing will not"


def _loop_behind_a_shift(x: int) -> int:
    y = 0
    while (x << 20) == 0:  # a real loop at the wide word; at the narrow one the header decides and never exits
        y = y + 1
    return y


def test_a_narrowing_that_leaves_nothing_buildable_keeps_the_widest_word() -> None:
    """A refusal inside the speculative narrow derivation is a failed narrowing, not a kernel that cannot be built."""
    options = dataclasses.replace(default_options(FMT), wint_min=16)
    result = holoso.synthesize(_loop_behind_a_shift, options, name="LoopBehindShift")
    assert result.int_format == IntFormat(24)
    (out,) = result.numerical_model.elaborate().run(1)
    assert isinstance(out, IntValue) and int(out) == 0


def _division_by_a_shift_past_the_narrow_word(x: int) -> int:
    return 5 // (x << 20)  # a real division at the wide word; at the narrow one the divisor is zero


def test_a_narrowing_the_refusal_gate_convicts_keeps_the_widest_word() -> None:
    """The gate's verdict on the narrow graph is part of whether the narrow word can build it at all."""
    options = dataclasses.replace(default_options(FMT), wint_min=16)
    result = holoso.synthesize(_division_by_a_shift_past_the_narrow_word, options, name="DivBehindShift")
    assert result.int_format == IntFormat(24)
    sim = result.numerical_model.elaborate()
    for x, want in ((1, 0), (-1, -1)):  # a quotient folded to a constant would answer zero for both
        (out,) = sim.run(x)
        assert isinstance(out, IntValue) and int(out) == want, x


def test_judgement_waits_for_the_graph_the_machine_actually_builds() -> None:
    """Refusal convicts what survives, and what survives depends on the word, so it may not run on a draft graph."""
    options = dataclasses.replace(default_options(FMT), wint_min=16)
    result = holoso.synthesize(_zero_div_behind_a_shift, options, name="ZeroDivErased")
    assert result.int_format == IntFormat(16)
    (out,) = result.numerical_model.elaborate().run(3)
    assert isinstance(out, IntValue) and int(out) == 0


def test_a_state_reset_past_16_bits_is_held_by_a_24_bit_word() -> None:
    """A slot's reset is no HIR node: it reaches the machine as the encoded snapshot alone."""
    options = dataclasses.replace(default_options(FloatFormat(8, 36)), wint_min=24)
    result = holoso.synthesize(_OversizedReset().step, options, name="ResetFits")
    assert result.int_format == IntFormat(24)
    (out,) = result.numerical_model.elaborate().run(0)
    assert isinstance(out, IntValue) and int(out) == 100_000


def test_a_literal_past_16_bits_is_held_by_a_24_bit_word() -> None:
    """The float format lends no width to a kernel carrying no float, so the kernel asks for what it needs."""

    def big(n: int) -> int:
        return n + 100_000

    options = dataclasses.replace(default_options(FloatFormat(8, 36)), wint_min=24)
    result = holoso.synthesize(big, options, name="WideEnough")
    assert result.int_format == IntFormat(24)
    (out,) = result.numerical_model.elaborate().run(-7)
    assert isinstance(out, IntValue) and int(out) == 99_993
