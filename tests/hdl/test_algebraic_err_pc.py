"""
Directed cosimulation of the error step register `err_pc` over kernels whose divider can fault: a faulting divider
firing latches the step on which it commits, a clean transaction leaves the register clear, and the transaction after
a fault clears it again. The numerical model does not simulate the error sideband, so only the RTL can show it.
Parametrized over the divider's output stage, which pushes the commit and with it the error later.
"""

import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import cocotb
import pytest
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner

from holoso import FloatFormat, OperatorOptions, Options
from holoso._backend.verilog import generate
from holoso._eel import lower
from holoso._mir import lower as lower_to_mir

from .._modelref import DEFAULT_UNROLL_MAX_TRIPS, build_lir, mir_options
from .hdl_common import REPO_ROOT, SIMULATORS, build_args, drive_reset, start_clock
from .._public import divsqrt_builds
from .. import _options as lean

FMT = FloatFormat(6, 18)


def _options(stage_output: int) -> Options:
    return Options(
        operator=OperatorOptions(
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fdivsqrt=lean.fdivsqrt(stage_output=stage_output),
            fmul_ilog2=lean.fmul_ilog2(),
            filog2=lean.filog2(),
            fcmp=lean.fcmp(),
        ),
        ffmt=FMT,
        wmultiplier=18,
    )


def _quotient(a: float, b: float) -> float:
    return a / b


def _hypot(y: float, x: float) -> float:
    return math.hypot(y, x)


def _speculated_hypot(a: float, b: float) -> float:
    if a > b:
        return a + b
    return math.hypot(a, b)


def _sqrt(x: float) -> float:
    return math.sqrt(x)


def _quotient_and_root(a: float, b: float) -> float:
    return a / b + math.sqrt(a)


class _Fault(Enum):
    """The operation of the divider firing that faults, by the value of its `op_sqrt` immediate."""

    QUOTIENT = False
    ROOT = True


@dataclass(frozen=True, slots=True)
class _Vector:
    values: tuple[float, ...]
    fault: _Fault | None


@dataclass(frozen=True, slots=True)
class _Case:
    name: str
    fn: Callable[..., float]
    builds: list[int]
    """What the divider is built for, as `divsqrt_builds` reads it: without one, a clean run proves nothing."""
    vectors: tuple[_Vector, ...]


CASES = (
    _Case(
        "quotient",
        _quotient,
        [0],
        (
            _Vector((1.0, 2.0), None),
            _Vector((1.0, 0.0), _Fault.QUOTIENT),
            _Vector((1.0, 2.0), None),
        ),
    ),
    _Case(
        "sqrt",
        _sqrt,
        [1],
        (
            _Vector((0.0,), None),
            _Vector((-1.0,), _Fault.ROOT),
            _Vector((0.0,), None),
        ),
    ),
    # One instance runs both operations, so its one error port must report either's fault at that firing's own step,
    # and neither's on a clean run after one.
    _Case(
        "quotient_and_root",
        _quotient_and_root,
        [2],
        (
            _Vector((4.0, 2.0), None),
            _Vector((4.0, 0.0), _Fault.QUOTIENT),
            _Vector((4.0, 2.0), None),
            _Vector((-4.0, 2.0), _Fault.ROOT),
            _Vector((0.0, 2.0), None),
        ),
    ),
    # The expansion's only error-bearing primitive is the root, over a sum of squares. The ORDINARY vector is the
    # one that discriminates: the two extremes pass even when the sum is wrong, since neither can go negative --
    # verified against a mutant that negates one square, which they miss and (3, 4) catches.
    _Case(
        "hypot",
        _hypot,
        [1],
        (
            _Vector((0.0, 0.0), None),
            _Vector((float("inf"), 2.0), None),
            _Vector((3.0, 4.0), None),
        ),
    ),
    # `FloatHypot` is speculatable, so if-conversion flattens this diamond and the expansion runs on the arm the
    # inputs did not take. That is the claim the flag rests on, and only the hardware can show the flag stays clear.
    _Case(
        "speculated_hypot",
        _speculated_hypot,
        [1],
        (
            _Vector((3.0, 1.0), None),
            _Vector((1.0, 3.0), None),
            _Vector((0.0, 0.0), None),
            _Vector((float("inf"), 1.0), None),
        ),
    ),
)


async def _settle(dut: Any) -> None:
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")


@cocotb.test()
async def err_pc_safe_algebraics(dut: Any) -> None:
    config = json.loads(os.environ["HOLOSO_ERR_CASE"])

    await start_clock(dut)
    await drive_reset(dut)
    dut.out_ready.value = 1

    async def invoke(bits: list[int]) -> int:
        while int(dut.in_ready.value) != 1:
            await _settle(dut)
        for name, value in zip(config["inputs"], bits, strict=True):
            getattr(dut, name).value = value
        dut.in_valid.value = 1
        await _settle(dut)
        dut.in_valid.value = 0
        while int(dut.out_valid.value) != 1:
            await _settle(dut)
        latched = int(dut.err_pc.value)
        await _settle(dut)
        return latched

    for vector in config["vectors"]:
        assert await invoke(vector["bits"]) == vector["err_pc"], vector["label"]


@pytest.mark.parametrize("stage_output", [0, 1])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("sim", SIMULATORS)
def test_safe_algebraic_err_pc(sim: str, case: _Case, stage_output: int) -> None:
    name = f"err_{case.name}_s{stage_output}"
    lir = build_lir(
        lower_to_mir(lower(case.fn, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(_options(stage_output))), name
    )
    verilog = generate(lir, {}).verilog
    assert divsqrt_builds(verilog) == case.builds, "the premise of this test"
    # A single block: the speculated hypot's diamond is flattened, so its root runs whichever arm the inputs take.
    (block,) = lir.blocks
    steps = {
        _Fault(bool(dict(op.drive.immediates)["op_sqrt"])): lir.block_base[block.index] + op.commit_cycle
        for op in block.ops
        if op.inst.operator.error_ports
    }
    gen_dir = REPO_ROOT / "build" / "holoso_gen" / f"{name}_w{FMT.wexp}_{FMT.wman}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    verilog_path = gen_dir / f"{name}.v"
    verilog_path.write_text(verilog)
    build_dir = REPO_ROOT / "build" / "cocotb" / sim / f"{name}_w{FMT.wexp}_{FMT.wman}"
    vectors = [
        {
            "bits": [FMT.encode(value).bits for value in vector.values],
            "err_pc": 0 if vector.fault is None else steps[vector.fault],
            "label": f"{case.name}{vector.values}",
        }
        for vector in case.vectors
    ]

    runner = get_runner(sim)
    runner.build(
        sources=[verilog_path],
        hdl_toplevel=name,
        build_args=build_args(sim),
        build_dir=str(build_dir),
        clean=True,
        timescale=("1ns", "1ps"),
    )
    runner.test(
        hdl_toplevel=name,
        test_module="tests.hdl.test_algebraic_err_pc",
        test_dir=str(REPO_ROOT),
        build_dir=str(build_dir),
        extra_env={
            "HOLOSO_ERR_CASE": json.dumps({"inputs": [port.name for port in lir.input_ports], "vectors": vectors})
        },
        results_xml=str(build_dir / "results.xml"),
    )
