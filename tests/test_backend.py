"""Elaboration tests for the generated Verilog backend (structural correctness under Icarus)."""

import itertools
import math
import random
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import zkf
from amaranth.hdl import Shape
import pytest

from holoso import (
    BoolType,
    FDivsqrtOptions,
    FFromIntOptions,
    FloatFormat,
    FloatValue,
    FMulILog2Options,
    IAbssOptions,
    IAddsOptions,
    IDivsOptions,
    IMulsOptions,
    IntFormat,
    IntValue,
    IPopcntOptions,
    IShftOptions,
    OperatorOptions,
    Options,
    synthesize,
)
from holoso._operators import (
    FAtan2Primitive,
    FCosPrimitive,
    FHypotPrimitive,
    FDivPrimitive,
    FSinPrimitive,
    FSqrtPrimitive,
    FRintPrimitive,
    HardwareOperator,
    IAddPrimitive,
    IShlPrimitive,
    IShrPrimitive,
    ICmpPrimitive,
    ISubPrimitive,
)
from holoso._operators._float import (
    FCordicOperator,
    FDivsqrtOperator,
    FFromIntOperator,
    FILog2Operator,
    FMulILog2Operator,
    FRintOperator,
)
from holoso._operators._int import (
    IAbsOperator,
    IAddOperator,
    IDivOperator,
    IMulOperator,
    IPopcntOperator,
    IShftOperator,
)
from holoso._backend.verilog._microcode import (
    build_microcode,
    f_input,
    read_codebook,
    immediate_inputs,
    write_codebook,
)
from holoso import SynthesisResult
from holoso._type import ScalarType
from holoso._value import ScalarValue
from holoso._eel import lower
from holoso._lir import write_events
from holoso._mir import lower as lower_to_mir

from ._modelref import (
    build_lir,
    build_ops,
    default_options,
    mir_options,
    DEFAULT_UNROLL_MAX_TRIPS,
    SharedLiveOut,
    SharedLiveOutBool,
)
from . import _options as lean
from ._primitives import primitives_of, random_operand
from ._public import divsqrt_builds, instance_count, knob_table, module_of

_requires_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")


def _options(fmt: FloatFormat) -> Options:
    return Options(
        operator=OperatorOptions(
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fdivsqrt=lean.fdivsqrt(),
            fmul_ilog2=lean.fmul_ilog2(),
            fcmp=lean.fcmp(),
        ),
        ffmt=fmt,
        wmultiplier=18,
    )


def _compile(name: str, verilog: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    vpath = tmp_path / f"{name}.v"
    vpath.write_text(verilog)
    cmd = ["iverilog", "-g2005", "-s", name, "-o", str(tmp_path / f"{name}.out"), str(vpath)]
    return subprocess.run(cmd, capture_output=True, text=True)


def _elaborate(name: str, verilog: str, tmp_path: Path) -> None:
    result = _compile(name, verilog, tmp_path)
    assert result.returncode == 0, result.stderr


def test_operator_instance_names_are_mnemonic_and_copy_index() -> None:
    def scale(a: float, b: float) -> float:
        return a * 4.0 + b * 8.0

    verilog = synthesize(scale, _options(FloatFormat(6, 18)), name="scale").verilog_output.verilog
    names = re.findall(r"^\S+ u_(\w+) \($", verilog, re.MULTILINE)
    assert sorted(names) == ["fadd_0", "fmul_ilog2_0"]  # both exponents ride one pooled scaler


def _integer_operators(ifmt: IntFormat) -> list[HardwareOperator]:
    return [
        IAddOperator.build(ifmt, IAddsOptions()),
        IAddOperator.build(ifmt, IAddsOptions(fast=True)),
        IDivOperator.build(ifmt, IDivsOptions()),
        IAbsOperator.build(ifmt, IAbssOptions()),
        IShftOperator.build(ifmt, IShftOptions()),
        IPopcntOperator.build(ifmt, IPopcntOptions()),
        *(IMulOperator.build(ifmt, IMulsOptions(stage_core_mul=stages), 18) for stages in range(4)),
    ]


def _mixed_format_operators(ffmt: FloatFormat, ifmt: IntFormat) -> list[HardwareOperator]:
    return [
        FFromIntOperator.build(ffmt, ifmt, lean.ffromint()),
        FFromIntOperator.build(
            ffmt,
            ifmt,
            lean.ffromint(
                stage_input=1,
                stage_output=1,
                stage_core=FFromIntOptions.CoreStages.NORMALIZE | FFromIntOptions.CoreStages.PACK,
            ),
        ),
        FRintOperator.build(ffmt, ifmt, lean.frint()),
        FRintOperator.build(ffmt, ifmt, lean.frint(stage_input=2)),
        FMulILog2Operator.build(ffmt, ifmt, lean.fmul_ilog2()),
        FMulILog2Operator.build(
            ffmt, ifmt, lean.fmul_ilog2(stage_input=1, stage_core=FMulILog2Options.CoreStages.DECODE)
        ),
        FILog2Operator.build(ffmt, ifmt, lean.filog2()),
    ]


def _contract_operators() -> list[HardwareOperator]:
    ffmt, ifmt = FloatFormat(6, 18), IntFormat(24)
    floats = OperatorOptions(
        fadd=lean.fadd(), fmul=lean.fmul(), fcmp=lean.fcmp(), ffma=lean.ffma(), fexp2=lean.fexp2(), flog2=lean.flog2()
    )
    ops = build_ops(Options(operator=floats, ffmt=ffmt, wmultiplier=18), ifmt.width)
    first_digit = FDivsqrtOptions.CoreStages.FIRST_DIGIT
    return [
        ops.fadd,
        ops.fmul,
        ops.fcmp,
        ops.ffma,
        ops.fexp2,
        ops.flog2,
        FDivsqrtOperator.build(ffmt, lean.fdivsqrt()),
        FDivsqrtOperator.build(ffmt, lean.fdivsqrt(fast=True, stage_input=2, stage_output=1, stage_core=first_digit)),
        *(
            FCordicOperator.build(ffmt, lean.fcordic(**knobs), 18)
            for knobs in ({}, {"stage_input": 1}, {"stage_core_mul": 2})
        ),
        *_mixed_format_operators(ffmt, ifmt),
        *_integer_operators(ifmt),
    ]


def test_an_instance_block_serves_exactly_what_its_primitives_vary_on() -> None:
    # Whatever subset of an operator's primitives an instance runs, its block keeps an immediate exactly where they
    # disagree on it, an operand port only where one of them reads it (the emitter connects no unread port), and every
    # other port as the unspecialized block has it (the microcode encodes a kept immediate by that shape, and the
    # emitter wires every error port), and it answers and times each of them as the block built for that primitive
    # alone does. The drives of an operator keep one timing or one transaction in flight at each.
    rng = random.Random(0)
    operators = _contract_operators()
    for operator in operators:
        primitives = primitives_of(operator)
        unspecialized = operator.block.signature.members
        for size in range(1, len(primitives) + 1):
            for subset in itertools.combinations(primitives, size):
                where = (operator.name, operator.block.name, [type(primitive).__name__ for primitive in subset])
                block = operator.instance_block(frozenset(subset))
                members = block.signature.members
                varied = {name for name in operator.immediate_ports if len({p.immediates[name] for p in subset}) > 1}
                assert {name for name in operator.immediate_ports if name in members} == varied, where
                assert all(name in members for name in operator.error_ports), where
                read = {port for primitive in subset for port in primitive.drive.operand_ports}
                assert {name for name in operator.operand_ports if name in members} <= read, where
                for name, member in members.items():
                    assert (member.flow, member.shape) == (unspecialized[name].flow, unspecialized[name].shape), where
                timing = block.timing
                for primitive in subset:
                    drive = primitive.drive
                    if isinstance(timing, zkf.Timing):
                        assert timing == drive.timing, where
                    else:
                        (kept,) = varied
                        assert timing[primitive.immediates[kept]] == drive.timing, where
                    assert all(port in members for port in drive.operand_ports), where
                    assert primitive.output_name in members, where
                    for _ in range(2):
                        operands = [random_operand(rng, ty) for ty in primitive.signature.operand_types]
                        assert primitive.evaluate(*operands, block=block) == primitive.evaluate(*operands), where
        timings = {primitive.drive.timing for primitive in primitives}
        assert len(timings) == 1 or all(t.initiation_interval >= t.latency >= 1 for t in timings), operator.name


def _net(scalar_type: ScalarType) -> str:
    return f"[{scalar_type.width - 1}:0] " if scalar_type.is_wide else ""


def _renderable_blocks(operator: HardwareOperator) -> list[zkf.Block]:
    """Every block an instance of `operator` can render: its own, and the one for each set of primitives it may run."""
    primitives = primitives_of(operator)
    subsets = (frozenset(s) for size in range(1, len(primitives) + 1) for s in itertools.combinations(primitives, size))
    return [operator.block, *(operator.instance_block(subset) for subset in subsets)]


def _pooled_probe(name: str, operators: list[HardwareOperator]) -> str:
    """
    A module instantiating each block an instance of each operator can render (`_renderable_blocks`) through the ports,
    widths, immediates and error ports the operator declares for itself, so a port it declares and its block lacks
    fails right here, followed by the blocks' converted modules.
    """
    blocks: dict[str, tuple[HardwareOperator, zkf.Block]] = {}
    for operator in operators:
        for block in _renderable_blocks(operator):
            blocks.setdefault(block.name, (operator, block))
    lines = [f"module {name};", "    wire clk = 1'b0;", "    wire rst = 1'b0;"]
    for index, (operator, block) in enumerate(blocks.values()):
        members = block.signature.members
        connections = [".clk(clk)", ".rst(rst)"] if block.clocked else []
        connections += [f".{port}(1'b0)" for port in ("in_valid", "out_ready") if port in members]
        for port, ty in operator.operand_ports.items():
            if port in members:
                lines.append(f"    wire {_net(ty)}u{index}_{port} = {ty.width}'d0;")
                connections.append(f".{port}(u{index}_{port})")
        for port, ty in operator.output_ports.items():
            if port in members:
                lines.append(f"    wire {_net(ty)}u{index}_{port};")
                connections.append(f".{port}(u{index}_{port})")
        for port in (name for name in operator.immediate_ports if name in members):
            connections.append(f".{port}({Shape.cast(members[port].shape).width}'d0)")
        for port in operator.error_ports:
            lines.append(f"    wire u{index}_{port};")
            connections.append(f".{port}(u{index}_{port})")
        lines.append(f"    _{name}_{block.name} u{index} ({', '.join(connections)});")
    return "\n".join([*lines, "endmodule", "", *(block.compile(prefix=f"_{name}_") for _, block in blocks.values())])


@_requires_iverilog
@pytest.mark.parametrize("width", (2, 3, 24, 33, 44))
def test_integer_operators_render_the_ports_they_declare(width: int, tmp_path: Path) -> None:
    # An odd width is mandatory because that is where the divider's ceiling can slip.
    name = f"int_probe_w{width}"
    _elaborate(name, _pooled_probe(name, _integer_operators(IntFormat(width))), tmp_path)


@_requires_iverilog
@pytest.mark.parametrize("wexp,wman,wint", ((6, 18, 44), (8, 36, 24), (3, 4, 12), (6, 18, 17)))
def test_mixed_format_operators_render_the_ports_they_declare(wexp: int, wman: int, wint: int, tmp_path: Path) -> None:
    # Several triples because the integer side is sized independently of the float one.
    name = f"mixed_probe_e{wexp}m{wman}i{wint}"
    operators = _mixed_format_operators(FloatFormat(wexp, wman), IntFormat(wint))
    _elaborate(name, _pooled_probe(name, operators), tmp_path)


@_requires_iverilog
@pytest.mark.parametrize("wexp,wman,fast", ((6, 18, True), (8, 24, True), (8, 24, False), (3, 5, False), (8, 37, True)))
def test_fdivsqrt_renders_the_ports_it_declares(wexp: int, wman: int, fast: bool, tmp_path: Path) -> None:
    # Both significand parities and both recurrences, which the kernel-level and cocotb coverage never all reach: the
    # core's digit count, the reach of its first-digit stage and the frame of each single-operation build depend on
    # WMAN's parity, and the radix-8 recurrence (`fast`) does not take a significand below 9 bits.
    name = f"fdivsqrt_probe_e{wexp}m{wman}_f{int(fast)}"
    fmt = FloatFormat(wexp, wman)
    first_digit = FDivsqrtOptions.CoreStages.FIRST_DIGIT
    operators: list[HardwareOperator] = [
        FDivsqrtOperator.build(fmt, lean.fdivsqrt(fast=fast)),
        FDivsqrtOperator.build(fmt, lean.fdivsqrt(fast=fast, stage_core=first_digit)),
        FDivsqrtOperator.build(fmt, lean.fdivsqrt(fast=fast, stage_input=2, stage_output=1, stage_core=first_digit)),
    ]
    _elaborate(name, _pooled_probe(name, operators), tmp_path)


@_requires_iverilog
def test_cordic_renders_the_ports_it_declares(tmp_path: Path) -> None:
    name = "fcordic_probe"
    _elaborate(name, _pooled_probe(name, [FCordicOperator.build(FloatFormat(6, 18), lean.fcordic(), 18)]), tmp_path)


def _rotating(x: float) -> tuple[float, float]:
    return math.sin(x), math.cos(x)


def _vectoring(y: float, x: float) -> tuple[float, float]:
    return math.atan2(y, x), math.hypot(y, x)


def _rotating_a_vectored_angle(y: float, x: float) -> float:
    return math.cos(math.atan2(y, x))


def _rotating_beside_vectoring(a: float, y: float, x: float) -> tuple[float, float]:
    return math.sin(a), math.atan2(y, x)


def _two_angles_one_measured(p: float, q: float, y: float, x: float) -> tuple[float, float, float]:
    return math.atan2(p, q), math.atan2(y, x), math.hypot(y, x)


def _rotating_beside_a_measured_angle(a: float, y: float, x: float) -> tuple[float, float, float]:
    return math.sin(a), math.atan2(y, x), math.hypot(y, x)


def _mirrored_angles_one_measured(y: float, x: float) -> tuple[float, float, float]:
    return math.atan2(y, x), math.atan2(-y, x), math.hypot(y, x)


@pytest.mark.parametrize(
    "kernel, instances, builds",
    [
        (_rotating, 1, [(False, True)]),
        (_vectoring, 1, [(True, True)]),
        (_rotating_a_vectored_angle, 1, [(None, False)]),
        (_rotating_beside_vectoring, 2, [(False, True), (True, False)]),
        (_two_angles_one_measured, 1, [(True, True)]),
        (_two_angles_one_measured, 2, [(True, True), (True, False)]),
        (_rotating_beside_a_measured_angle, 1, [(None, True)]),
        (_mirrored_angles_one_measured, 2, [(True, True), (True, False)]),
    ],
    ids=lambda value: value.__name__.strip("_") if callable(value) else None,
)
def test_a_cordic_instance_renders_the_block_its_firings_need(
    kernel: Callable[..., object], instances: int, builds: list[tuple[bool | None, bool]]
) -> None:
    # A rotation and a vectoring issued together take an instance each, so each renders a block for its own drive
    # alone; an instance running both keeps the immediate. A vectoring whose magnitude nothing reads leaves it out, so
    # an instance builds the magnitude exactly where one of its firings needs it -- neither more (wasted fabric) nor
    # less.
    # Each `(vectoring, length)` is the ZKF specialization the instance must render.
    options = Options(
        operator=OperatorOptions(
            fmul=lean.fmul(), fmul_ilog2=lean.fmul_ilog2(), fcordic=lean.fcordic(instances=instances)
        ),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
    )
    name = f"cordic_block_{kernel.__name__.strip('_')}_x{instances}"
    verilog = synthesize(kernel, options, name=name).verilog_output.verilog
    rendered = []
    for index in range(instance_count(verilog, "fcordic")):
        knobs = dict(line.split(": ", 1) for line in knob_table(verilog, f"u_fcordic_{index}"))
        rendered.append((knobs["_vectoring"], knobs["_length"]))
    assert sorted(rendered) == sorted((str(vectoring), str(length)) for vectoring, length in builds)


def _sine_and_cosine(a: float) -> tuple[float, float]:
    return math.sin(a), math.cos(a)


def _angle_and_magnitude(y: float, x: float) -> tuple[float, float]:
    return math.atan2(y, x), math.hypot(y, x)


def _sorted_and_ordered(a: float, b: float) -> tuple[float, float, bool]:
    return min(a, b), max(a, b), a < b


def _difference_and_order(a: int, b: int) -> tuple[int, bool, bool, bool]:
    return a - b, a < b, a == b, a > b


def _truncated_both_ways(x: float) -> tuple[int, float]:
    return int(x), float(int(x))


def _quotient_and_remainder(a: int, b: int) -> tuple[int, int]:
    return a // b, a % b


@pytest.mark.parametrize(
    "kernel, operator, taps",
    [
        (_sine_and_cosine, "fcordic", 2),
        (_angle_and_magnitude, "fcordic", 2),
        (_sorted_and_ordered, "fcmp", 3),
        (_difference_and_order, "iadds", 4),
        (_truncated_both_ways, "frint", 2),
        (_quotient_and_remainder, "idivs", 2),
    ],
)
def test_the_results_one_drive_answers_are_one_firing(kernel: Callable[..., object], operator: str, taps: int) -> None:
    options = Options(
        operator=OperatorOptions(
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fcmp=lean.fcmp(),
            fcordic=lean.fcordic(),
            frint=lean.frint(),
            ffromint=lean.ffromint(),
            fmul_ilog2=lean.fmul_ilog2(),
            idivs=IDivsOptions(),
        ),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
        wint_min=16,
    )
    lir = build_lir(lower_to_mir(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), "one_drive")
    (firing,) = [op for block in lir.blocks for op in block.ops if op.inst.operator.name == operator]
    assert len(firing.writes) == taps


def _twin_angles_by_sign(y: float, x: float) -> tuple[float, float, float]:
    return math.atan2(abs(y), x), math.atan2(abs(-y), x) * 2.0, math.hypot(y, x)


def _twin_angles_by_truth(y: float, x: float) -> tuple[float, float, float]:
    return math.atan2(float(bool(y)), x), math.atan2(float(bool(abs(y))), x) * 2.0, math.hypot(float(bool(y)), x)


@pytest.mark.parametrize("kernel", [_twin_angles_by_sign, _twin_angles_by_truth])
def test_equivalent_angles_and_their_magnitude_are_one_cordic_firing(kernel: Callable[..., object]) -> None:
    # Two spellings of one angle become one operation once lowering collapses their signs or truth casts, and the
    # magnitude of the same pair rides that very firing.
    options = Options(
        operator=OperatorOptions(
            fadd=lean.fadd(), fmul=lean.fmul(), fmul_ilog2=lean.fmul_ilog2(), fcordic=lean.fcordic()
        ),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
    )
    lir = build_lir(lower_to_mir(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), "twins")
    firings = [op for block in lir.blocks for op in block.ops if op.inst.operator.name == "fcordic"]
    assert len(firings) == 1


@_requires_iverilog
def test_kernel_with_division_elaborates(tmp_path: Path) -> None:
    def blend(a: float, b: float, c: float) -> float:
        return a / b + c * 2.0

    verilog = synthesize(blend, _options(FloatFormat(6, 18)), name="blend").verilog_output.verilog
    _elaborate("blend", verilog, tmp_path)


@_requires_iverilog
def test_constant_only_module_elaborates(tmp_path: Path) -> None:
    # No inputs and an all-constant output leave the wide bank empty, so the register array must be omitted rather
    # than declared zero-length.
    def const_only() -> float:
        return 3.5

    verilog = synthesize(const_only, _options(FloatFormat(8, 24)), name="const_only").verilog_output.verilog
    _elaborate("const_only", verilog, tmp_path)


def test_boolean_output_port_is_one_bit_and_assigned() -> None:
    class Trigger:
        def __init__(self) -> None:
            self.high = 1.0
            self.low = -1.0
            self.y = False

        def __call__(self, x: float) -> bool:
            if x > self.high:
                self.y = True
            elif x < self.low:
                self.y = False
            return self.y

    result = synthesize(Trigger().__call__, _options(FloatFormat(8, 24)), name="bool_trigger")
    (port,) = [port for port in result.output_ports if port.name == "state_y"]
    assert isinstance(port.scalar_type, BoolType)
    assert port.width == 1
    verilog = result.verilog_output.verilog
    assert re.search(r"\boutput wire state_y\b", verilog)
    assert re.search(r"\bassign state_y = bregs\[\d+\];", verilog)


def test_boolean_input_port_is_one_bit_and_loaded() -> None:
    def passthrough(flag: bool) -> bool:
        return flag

    result = synthesize(passthrough, _options(FloatFormat(8, 24)), name="bool_input")
    (port,) = result.input_ports
    assert port.name == "in_flag"
    assert isinstance(port.scalar_type, BoolType)
    assert port.width == 1
    verilog = result.verilog_output.verilog
    assert re.search(r"\binput  wire in_flag\b", verilog)
    assert re.search(r"\bbregs\[\d+\] <= in_flag;", verilog)
    assert re.search(r"\bassign out_0 = bregs\[\d+\];", verilog)


@_requires_iverilog
def test_boolean_only_stateful_module_elaborates(tmp_path: Path) -> None:
    class Toggle:
        def __init__(self) -> None:
            self.flag = False

        def __call__(self) -> bool:
            self.flag = not self.flag
            return self.flag

    result = synthesize(Toggle().__call__, _options(FloatFormat(8, 24)), name="bool_toggle")
    assert result.input_ports == []
    (port,) = result.output_ports
    assert port.name == "state_flag"
    assert isinstance(port.scalar_type, BoolType)
    verilog = result.verilog_output.verilog
    assert re.search(r"\bassign state_flag = ~?bregs\[\d+\];", verilog)  # the tap may ride an inversion
    assert not re.search(r"\bregs\[\d+\] <=", verilog)
    _elaborate("bool_toggle", verilog, tmp_path)


@_requires_iverilog
def test_state_slot_folded_sign_coexists_with_sibling_port(tmp_path: Path) -> None:
    # A public attribute `y_d` becomes the port state_y_d; a sibling slot `y` whose boundary copy carries a folded sign
    # is conditioned inline in the state install. Both must elaborate cleanly together.
    class Collide:
        def __init__(self) -> None:
            self.y = 0.0
            self.y_d = 0.0
            self._p = 0.0

        def __call__(self, x: float) -> float:
            self.y_d = self._p
            self.y = -self._p
            self._p = x
            return self.y

    verilog = synthesize(Collide().__call__, _options(FloatFormat(8, 24)), name="collide_state").verilog_output.verilog
    _elaborate("collide_state", verilog, tmp_path)


@_requires_iverilog
def test_ekf1_stateless_elaborates(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import ekf1_stateless

    result = synthesize(ekf1_stateless.update_x_P, _options(FloatFormat(6, 18)), name="update_x_P")
    _elaborate("update_x_P", result.verilog_output.verilog, tmp_path)


@_requires_iverilog
def test_ekf1_stateful_elaborates(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import ekf1_stateful

    filt = ekf1_stateful.Ekf1(
        x=[0.0, 0.0, 0.0], P_urt=[1.0, 0.0, 0.0, 1.0, 0.0, 1.0], R_diag=[1.0, 1.0], Q_diag=np.array([1.0, 1.0, 1.0])
    )
    result = synthesize(filt.update, _options(FloatFormat(6, 18)), name="ekf1_stateful")
    _elaborate("ekf1_stateful", result.verilog_output.verilog, tmp_path)


def _sorted_pair(a: float, b: float) -> tuple[float, float]:
    return min(a, b), max(a, b)


def test_wide_multi_output_operator_elaborates_with_per_port_lanes(tmp_path: Path) -> None:
    options = Options(operator=OperatorOptions(fcmp=lean.fcmp()), ffmt=FloatFormat(6, 18), wmultiplier=18)
    verilog = synthesize(_sorted_pair, options, name="sort_probe").verilog_output.verilog
    for port in ("min", "max"):
        assert re.search(rf"wire\s+\[WFLT-1:0\]\s+s_fcmp_0_{port}\s*;", verilog), "per-port combinational result wire"
        assert re.search(
            rf"regs\[\d+\] <= s_fcmp_0_{port}\b", verilog
        ), "the wide write must read the combinational output wire directly"
    assert ".min(" in verilog and ".max(" in verilog
    if shutil.which("iverilog") is None:
        pytest.skip("iverilog not installed")
    _elaborate("sort_probe", verilog, tmp_path)


def _and_gate(a: bool, b: bool, /) -> bool:
    return a and b


def _madd_only(a: float, b: float, c: float) -> float:
    return a * b + c


@_requires_iverilog
def test_unused_register_bank_is_omitted(tmp_path: Path) -> None:
    # A purely-boolean kernel uses no wide bank, and an arithmetic kernel with no booleans uses no boolean bank. The
    # count localparam is stated either way; what must not appear is the register array itself, which at zero length
    # is illegal Verilog.
    bool_v = synthesize(_and_gate, _options(FloatFormat(8, 24)), name="and_gate").verilog_output.verilog
    assert re.search(r"\bNREG\s*=\s*0;", bool_v), "the premise of this test"
    assert not re.search(r"\bregs\s*\[", bool_v) and "[0:-1]" not in bool_v
    _elaborate("and_gate", bool_v, tmp_path)

    float_v = synthesize(_madd_only, _options(FloatFormat(8, 24)), name="madd_only").verilog_output.verilog
    assert re.search(r"\bNBREG\s*=\s*0;", float_v), "the premise of this test"
    assert not re.search(r"\bbregs\s*\[", float_v) and "[0:-1]" not in float_v
    _elaborate("madd_only", float_v, tmp_path)


@_requires_iverilog
@pytest.mark.parametrize("bank", ["wide", "bool"])
def test_a_boundary_install_coexisting_with_opcode_writes_elaborates(bank: str, tmp_path: Path) -> None:
    # The boundary install outranks the opcode arm on the same register.
    # It is safe because every opcode write lands by its exit PC, so none executes alongside the install; the wide
    # kernel is cosimulated in test_cosim.py, so here only the premise and the elaboration are checked.
    kernel = SharedLiveOut().step if bank == "wide" else SharedLiveOutBool().step
    name = f"shared_live_out_{bank}"
    verilog = synthesize(kernel, _options(FloatFormat(6, 18)), name=name).verilog_output.verilog
    bank_name = "regs" if bank == "wide" else "bregs"
    coexisting = re.search(
        rf"^\s*if \(out_valid && out_ready\) {bank_name}\[\d+\] <= [^;]+;\n\s*else (?:if|case) \(uc_op_",
        verilog,
        re.MULTILINE,
    )
    assert coexisting, "the premise needs a boundary-installing slot whose own register also takes opcode writes"
    _elaborate(name, verilog, tmp_path)


_INT_OPTIONS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fcmp=lean.fcmp(),  # a min alone leaves the max lane untapped
        imuls=IMulsOptions(),
        ffromint=lean.ffromint(),
        frint=lean.frint(),
    ),
    ffmt=FloatFormat(6, 18),
    wint_min=34,  # wider than the float, so a port sized at WFLT would silently lose its top bits
    wmultiplier=18,
)


class _IntegerKernel:
    """One instance of every wide site an integer reaches: both conversions, both slot installs, a negative reset."""

    def __init__(self) -> None:
        self._n = -3  # negative, so the reset literal exercises two's complement and not only the width
        self._prev = 0

    def step(self, a: int, b: int, n: int, x: float) -> tuple[int, int, int, int, int, bool, float, int]:
        # Exporting the slot's OLD value keeps it live to the boundary, which is what makes the install a
        # boundary copy -- the one arm that taps a slot through a conditioner rather than an opcode write.
        previous = self._prev
        self._n = self._n + a
        self._prev = b
        return (
            self._n,
            previous,
            abs(a - b) * (a & b) ^ ~a,
            (a << 3) // 7,
            a >> n,
            a > b,
            float(a) + min(x, float(b)),
            int(math.floor(x)),
        )


def _instantiation(verilog: str, mnemonic: str) -> str:
    found = re.search(rf"^\w+ u_{mnemonic}_\d+ \(\n.*?\n\);", verilog, re.S | re.MULTILINE)
    assert found is not None, f"{mnemonic} is not instantiated"
    return found.group()


@pytest.fixture(scope="module")
def _integer_result() -> SynthesisResult:
    return synthesize(_IntegerKernel().step, _INT_OPTIONS, name="int_kernel")


_INT34_MIN, _INT34_MAX = -8589934592, 8589934591  # spelled out: the reference must not share the code under test


def _clamp34(value: int) -> int:
    return min(max(value, _INT34_MIN), _INT34_MAX)


def _decode(value: object) -> int | float | bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, FloatValue):
        return float(value)
    assert isinstance(value, IntValue)
    return int(value)


def test_an_integer_kernel_model_matches_python_beyond_the_float_width(_integer_result: SynthesisResult) -> None:
    """The vectors exceed the signed 24-bit float word in both signs, where a WFLT-sized lane would truncate."""

    def wrap(value: int) -> int:
        return ((value - _INT34_MIN) % (2 * -_INT34_MIN)) + _INT34_MIN

    sim = _integer_result.numerical_model.elaborate()
    n_state, prev_state = -3, 0
    # Each float sum is exactly representable at e6m18 so the reference stays independent of the operator model.
    vectors = [(2**30, -(2**30), 3, 1.5), (-(2**30), 2**30, 1, -(2.0**29)), (2**25, -(2**25), 5, 0.25), (5, 3, 0, 0.5)]
    for a, b, n, x in vectors:
        n_state = _clamp34(n_state + a)
        expected: list[int | float | bool] = [
            n_state,
            prev_state,
            _clamp34(_clamp34(_clamp34(abs(_clamp34(a - b))) * (a & b)) ^ ~a),
            wrap(a << 3) // 7,
            a >> n,
            a > b,
            float(a) + min(x, float(b)),
            math.floor(x),
        ]
        prev_state = b
        assert [_decode(value) for value in sim.run(a, b, n, x)] == expected, (a, b, n, x)


def test_a_float_port_consumes_its_sign_fields_and_an_integer_port_declares_its_own_width(
    _integer_result: SynthesisResult,
) -> None:
    """
    The sign fields a float operand port is allocated (the set is the next test's) condition what the port reads, and
    the read mux feeding an integer port must be as wide as the register rather than as the float -- the silent half,
    which elaborates either way and drops the top bits.
    """
    verilog = _integer_result.verilog_output.verilog
    for flag in ("negate", "absolute"):
        assert re.search(
            rf"^\s*\.a\(\{{.*\buc_frint_\d+_a_{flag}\b.*\}}\),?$", _instantiation(verilog, "frint"), re.MULTILINE
        )
    assert re.search(r"reg  \[WINT-1:0\] s_iadds_\w+_a;", verilog)
    assert re.search(r"wire \[WINT-1:0\] s_frint_\w+_y_int;", verilog)
    assert re.search(r"reg  \[WFLT-1:0\] s_frint_\w+_a;", verilog)


def test_only_a_float_port_is_allocated_a_microcode_sign_field(_integer_result: SynthesisResult) -> None:
    """
    The literal field set for this known kernel: float operand ports only -- no integer port and no result, a result
    never being conditioned at its producer.
    """
    fields = set(re.findall(r"\buc_(\w+?)_(negate|absolute)\b", _integer_result.verilog_output.verilog))
    ports = ("fadd_0_a", "fadd_0_b", "fcmp_0_a", "fcmp_0_b", "frint_0_a")
    assert fields == {(port, flag) for port in ports for flag in ("negate", "absolute")}


def test_a_sign_flag_that_never_varies_leaves_the_microcode_rom() -> None:
    """`x - y` negates the operand that `x + y` reads as it is, and nothing takes an absolute value."""

    def kernel(x: float, y: float) -> tuple[float, float]:
        return x + y, x - y

    verilog = synthesize(kernel, default_options(FloatFormat(6, 18))).verilog_output.verilog
    fields = dict(
        re.findall(r"^wire\s+(?:\[[^]]+\]\s*)?(uc_fadd_0_\w+?_(?:negate|absolute)) = ([^;]+);", verilog, re.MULTILINE)
    )
    assert len(fields) == 4, fields
    assert sum(value.startswith("ucode_word[") for name, value in fields.items() if name.endswith("_negate")) == 1
    assert all(value == "1'd0" for name, value in fields.items() if name.endswith("_absolute")), fields


def test_an_integer_state_slot_resets_to_its_own_word(_integer_result: SynthesisResult) -> None:
    """
    Silent otherwise: the float codec answers a legal-looking literal for every integer, so the slot comes up
    holding the encoding of a float rather than its own reset, at the float's width rather than the register's.
    """
    snapshots = [
        text.strip() for text in _integer_result.verilog_output.verilog.splitlines() if "reset snapshot" in text
    ]
    assert any("<= 34'h3fffffffd;" in text for text in snapshots), snapshots  # -3 in two's complement at WREG
    sim = _integer_result.numerical_model.elaborate()
    assert _decode(sim.run(10, 2, 0, 0.0)[0]) == -3 + 10
    sim.reset()
    assert _decode(sim.run(1, 2, 0, 0.0)[0]) == -3 + 1, "the reset must restore -3, not clear the register"


def test_the_boundary_installed_integer_slot_taps_its_conditioner(_integer_result: SynthesisResult) -> None:
    # The boundary install taps the slot through its conditioner -- the only integer tap on that emitter arm -- and
    # emits the boundary copy from the tap source to the slot register: from the register `b` loads into, to the one
    # `previous` reads the old value of `_prev` from.
    verilog = _integer_result.verilog_output.verilog
    (slot,) = re.findall(r"^assign out_1 = (regs\[\d+\]);$", verilog, re.MULTILINE)
    (source,) = re.findall(r"if \(in_ready && in_valid\) (regs\[\d+\]) <= in_b;", verilog)
    assert f"if (out_valid && out_ready) {slot} <= {source};" in verilog


def test_an_integer_port_declares_itself_signed(_integer_result: SynthesisResult) -> None:
    """A wider signed consumer zero-fills an unsigned port, so a negative integer arrives as a large positive one."""
    declared = {
        name: qualifiers
        for qualifiers, name in re.findall(r"wire (.*?)(\w+),$", _integer_result.verilog_output.verilog, re.M)
    }
    assert declared["in_a"] == "signed [33:0] " and declared["out_0"] == "signed [33:0] "
    assert declared["in_x"] == "[23:0] ", "a float is a bit pattern, not a signed number"


@_requires_iverilog
def test_an_integer_kernel_emits_rtl_that_elaborates(_integer_result: SynthesisResult, tmp_path: Path) -> None:
    """Every wide site keyed on float rather than on the port's own family, so none of this could be rendered."""
    _elaborate("int_kernel", _integer_result.verilog_output.verilog, tmp_path)


def _offset_by_one(x: float) -> float:
    return x + 1.0


def test_a_float_write_fills_the_wide_high_bits_with_dont_care() -> None:
    """The adopted bit-fill policy: don't-care high bits when WREG > WFLT, no fill machinery at all at gap 0."""
    gapped = synthesize(
        _offset_by_one,
        Options(operator=OperatorOptions(fadd=lean.fadd()), ffmt=FloatFormat(6, 18), wint_min=33, wmultiplier=18),
        name="Gap9",
    )
    assert "{{(WREG-WFLT){1'bx}}, s_fadd" in gapped.verilog_output.verilog
    flat = synthesize(
        _offset_by_one,
        Options(operator=OperatorOptions(fadd=lean.fadd()), ffmt=FloatFormat(6, 18), wmultiplier=18),
        name="Gap0",
    )
    assert "1'bx" not in flat.verilog_output.verilog


def test_the_microcode_rom_attributes_reach_its_read_register() -> None:
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
        ucode_rom_attrs={"rom_style": "block"},
    )
    verilog = synthesize(_madd_only, options, name="ucode_rom_attrs").verilog_output.verilog
    assert re.search(r'^\(\* rom_style = "block" \*\)\nreg \[UCW-1:0\] ucode_q;', verilog, re.M)


@_requires_iverilog
def test_a_boolean_synthesis_attribute_renders_as_an_integer(tmp_path: Path) -> None:
    # A Python bool is an int, and an attribute mapping holding one must print as Verilog does a number.
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
        ucode_rom_attrs={"keep": True},
    )
    verilog = synthesize(_madd_only, options, name="bool_attr").verilog_output.verilog
    assert "(* keep = 1 *)" in verilog
    _elaborate("bool_attr", verilog, tmp_path)


@_requires_iverilog
def test_a_string_synthesis_attribute_keeps_its_quotes(tmp_path: Path) -> None:
    # Intel's `altera_attribute` takes a quoted setting inside its own string value.
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul()),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
        ucode_rom_attrs={"altera_attribute": '-name RAM_STYLE "M20K" -name PATH \\rom'},
    )
    verilog = synthesize(_madd_only, options, name="quoted_attr").verilog_output.verilog
    assert '(* altera_attribute = "-name RAM_STYLE \\"M20K\\" -name PATH \\\\rom" *)' in verilog
    _elaborate("quoted_attr", verilog, tmp_path)


def _divide_and_root(a: float, b: float, c: float) -> float:
    return a / b + math.sqrt(c)


def _rotate_and_vector(a: float, y: float, x: float) -> float:
    return math.sin(a) + math.atan2(y, x)


def _rotate_and_measure(a: float, y: float, x: float) -> float:
    return math.sin(a) + math.atan2(y, x) + math.hypot(y, x)


def _two_roundings(x: float, y: float) -> float:
    return float(math.floor(x)) + float(math.ceil(y))


def _add_subtract_and_shift(a: int, b: int, n: int) -> tuple[int, bool, int]:
    return (a + b) - (a << n), a < b, b >> n


# What each operation drives on its operator's immediate, as the blocks document the encodings.
_SELECTED: dict[type, int] = {
    FDivPrimitive: 0,
    FSqrtPrimitive: 1,
    FSinPrimitive: 0,
    FCosPrimitive: 0,
    FAtan2Primitive: 1,
    FHypotPrimitive: 1,
    IAddPrimitive: 0,
    ISubPrimitive: 1,
    ICmpPrimitive: 1,
    IShlPrimitive: 0,
    IShrPrimitive: 1,
}


@pytest.mark.parametrize(
    "kernel, checks",
    [
        (_divide_and_root, {FDivPrimitive, FSqrtPrimitive}),
        (_rotate_and_vector, {FSinPrimitive, FAtan2Primitive}),
        (_rotate_and_measure, {FSinPrimitive, FAtan2Primitive, FHypotPrimitive}),
        (_two_roundings, {FRintPrimitive}),
        (_add_subtract_and_shift, {IAddPrimitive, ISubPrimitive, ICmpPrimitive, IShlPrimitive, IShrPrimitive}),
    ],
)
def test_each_firing_drives_its_operation_on_the_immediate_on_its_issue_step(
    kernel: Callable[..., object], checks: set[type]
) -> None:
    # The numerical model never reads the microcode, so an immediate value on the wrong step, or the wrong value, passes
    # every model comparison and shows only in an RTL simulation. Where the instance keeps a timing per immediate value,
    # the entry at the value driven is the latency the firing was scheduled at.
    fmt = FloatFormat(6, 18)
    operator = OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fmul_ilog2=lean.fmul_ilog2(),
        fcmp=lean.fcmp(),
        fcordic=lean.fcordic(),
        frint=lean.frint(),
        ffromint=lean.ffromint(),
    )
    options = Options(operator=operator, ffmt=fmt, wmultiplier=18, wint_min=16)
    lir = build_lir(lower_to_mir(lower(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)), "immediate")
    events = write_events(lir)
    fields = build_microcode(lir, read_codebook(lir), write_codebook(events), events)
    driven: dict[str, set[int]] = {}
    checked: set[type] = set()
    for block in lir.blocks:
        for op in block.ops:
            ports = immediate_inputs(lir, op.inst)
            if not ports:
                continue
            (port,) = ports
            step = lir.block_base[block.index] + op.issue_cycle
            for primitive, _ in op.taps:
                checked.add(type(primitive))
                if isinstance(primitive, FRintPrimitive):
                    expected = int(primitive.rounding)
                else:
                    expected = _SELECTED[type(primitive)]
                assert fields[f_input(op.inst.name, port)].values[step] == expected, (
                    op.inst.name,
                    type(primitive).__name__,
                )
                driven.setdefault(op.inst.name, set()).add(expected)
                timing = lir.instances[op.inst].timing
                if not isinstance(timing, zkf.Timing):
                    scheduled = zkf.Timing(op.commit_cycle - op.issue_cycle, op.initiation_interval)
                    assert timing[expected] == scheduled, (op.inst.name, type(primitive).__name__)
    assert any(len(values) > 1 for values in driven.values()), "the premise: an instance driving two values"
    assert checked >= checks, "the premise: every primitive of the kernel checked on an instance driving two values"


def _floor_alone(x: float) -> int:
    return math.floor(x)


def _floor_beside_ceil(x: float) -> tuple[int, int]:
    return math.floor(x), math.ceil(x)


def _sum_alone(a: int, b: int) -> int:
    return a + b


def _difference_alone(a: int, b: int) -> int:
    return a - b


def _sum_beside_difference(a: int, b: int) -> tuple[int, int]:
    return a + b, a - b


def _left_alone(a: int, n: int) -> int:
    return a << n


def _left_beside_right(a: int, n: int) -> tuple[int, int]:
    return a << n, a >> n


@pytest.mark.parametrize(
    "kernel, operator, immediate, held",
    [
        (_floor_alone, "frint", "round_mode", True),
        (_floor_beside_ceil, "frint", "round_mode", False),
        (_sum_alone, "iadds", "sub", True),
        (_difference_alone, "iadds", "sub", True),
        (_sum_beside_difference, "iadds", "sub", False),
        (_left_alone, "ishft", "right", True),
        (_left_beside_right, "ishft", "right", False),
    ],
)
def test_an_instance_holds_inside_the_immediate_its_primitives_agree_on(
    kernel: Callable[..., object], operator: str, immediate: str, held: bool
) -> None:
    # The block an instance renders drops the input the firings bound to it all give one value, and with it the
    # microcode field that would drive it; where they disagree, the input stays and the field drives it per firing.
    options = Options(
        operator=OperatorOptions(fadd=lean.fadd(), frint=lean.frint(), ffromint=lean.ffromint()),
        ffmt=FloatFormat(6, 18),
        wmultiplier=18,
        wint_min=16,
    )
    verilog = synthesize(kernel, options, name="held").verilog_output.verilog
    module = module_of(verilog, f"u_{operator}_0")
    (ports,) = re.findall(rf"^module {re.escape(module)}\(([^)]*)\);$", verilog, re.MULTILINE)
    assert (immediate in ports.split(", ")) != held
    assert (re.search(rf"\buc_{operator}_0_{immediate}\b", verilog) is not None) != held


def test_the_model_evaluates_each_firing_on_the_block_its_instance_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    # The MIR interpreter evaluates every operation on the operator's block, so a specialization computing otherwise
    # shows only where the numerical model evaluates on the block the instance renders: here an adder that only adds,
    # whose block holds `sub` inside.
    blocks: list[zkf.Block | None] = []
    evaluate = IAddPrimitive.evaluate

    def spy(self: IAddPrimitive, *operands: ScalarValue, block: zkf.Block | None = None) -> ScalarValue:
        blocks.append(block)
        return evaluate(self, *operands, block=block)

    monkeypatch.setattr(IAddPrimitive, "evaluate", spy)
    options = Options(operator=OperatorOptions(fadd=lean.fadd()), ffmt=FloatFormat(6, 18), wmultiplier=18, wint_min=16)
    simulator = synthesize(_sum_alone, options, name="specialized").numerical_model.elaborate()
    blocks.clear()
    (value,) = simulator.run(1, 2)
    assert isinstance(value, IntValue) and int(value) == 3
    assert blocks and all(block is not None and "sub" not in block.signature.members for block in blocks)


def _root(x: float) -> float:
    return math.sqrt(x)


def test_an_instance_renders_the_block_for_the_operations_bound_to_it() -> None:
    # A divider that only takes roots has no divisor port, no read field for one and no immediate.
    options = Options(operator=OperatorOptions(fdivsqrt=lean.fdivsqrt()), ffmt=FloatFormat(6, 18), wmultiplier=18)
    verilog = synthesize(_root, options, name="root").verilog_output.verilog
    assert divsqrt_builds(verilog) == [1]
    assert not re.search(r"\buc_fdivsqrt_0_b", verilog)
