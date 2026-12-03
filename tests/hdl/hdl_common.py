"""
Shared scaffolding for the simulator-driven tests: the build helpers (simulator selection and flags), the stimulus
seed, and the cocotb clock and reset.
"""

import os
from pathlib import Path
from typing import Any

from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

REPO_ROOT = Path(__file__).resolve().parents[2]

SIMULATORS = (os.environ["SIM"],) if "SIM" in os.environ else ("icarus", "verilator")

VERILATOR_BUILD_ARGS = [
    "--timing",
    "-Wno-fatal",
    "-Wno-DECLFILENAME",
    "-Wno-UNUSEDSIGNAL",
    "-Wno-WIDTH",
    "-Wno-CMPCONST",
]


def build_args(sim: str) -> list[str]:
    """Icarus reads the generated Verilog as Verilog-2005, as README asks (its SystemVerilog mode misses time zero)."""
    return VERILATOR_BUILD_ARGS if sim == "verilator" else ["-g2005"]


def get_seed(default: int = 0x9E3779B97F4A7C15) -> int:
    return int(os.environ.get("HOLOSO_TEST_SEED", hex(default)), 0)


async def start_clock(dut: Any, period_ns: int = 10) -> None:
    Clock(dut.clk, period_ns, unit="ns").start()
    await FallingEdge(dut.clk)


async def drive_reset(dut: Any, cycles: int = 4) -> None:
    dut.rst.value = 1
    if hasattr(dut, "in_valid"):
        dut.in_valid.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)
