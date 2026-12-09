"""End-to-end tests of the public synthesize() API, the report, artifact writing, and the generated testbench."""

import math
import re
from pathlib import Path

import holoso
from holoso import (
    FAddOptions,
    FloatFormat,
    OperatorOptions,
    Options,
)
from . import _options as lean
from ._modelref import instantiated_modules
from ._public import knob_table, module_of


def _kernel(a: float, b: float) -> float:  # module-level so inspect.getsource works
    return (a - b) * 0.25 + a * b


FMT32 = FloatFormat(8, 24)


def _ops(fmt: FloatFormat = FMT32) -> Options:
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


def _has_localparam(verilog: str, name: str, value: int) -> bool:
    return (
        re.search(rf"^localparam\s+(?:\[[^\]]+\]\s+)?{re.escape(name)}\s*=\s*{value};", verilog, re.MULTILINE)
        is not None
    )


def test_constant_only_module_keeps_operator_configured_format() -> None:
    def const_only() -> float:
        return 3.5

    fmt = FloatFormat(6, 18)
    result = holoso.synthesize(const_only, _ops(fmt))
    assert instantiated_modules(result) == set()
    assert result.numerical_model.float_format == fmt
    assert _has_localparam(result.verilog_output.verilog, "WFLT", fmt.wfull)
    assert [(p.name, p.width) for p in result.output_ports] == [("out_0", fmt.wfull)]
    assert result.numerical_model.elaborate().run() == [fmt.encode(3.5)]


def test_synthesize_threads_pipeline_stages() -> None:
    base = holoso.synthesize(_kernel, _ops())
    staged = holoso.synthesize(
        _kernel,
        Options(
            operator=OperatorOptions(
                fadd=lean.fadd(stage_core=FAddOptions.CoreStages.DECODE),
                fmul=lean.fmul(stage_core_mul=2),
                fdivsqrt=lean.fdivsqrt(),
                fmul_ilog2=lean.fmul_ilog2(),
                fcmp=lean.fcmp(),
            ),
            ffmt=FMT32,
            wmultiplier=18,
        ),
    )
    # Both additions lie on the critical path, so the schedule pays one cycle for each one's stage.
    assert (base.latency, staged.latency) == ((8, 8), (10, 10))
    base_v, staged_v = base.verilog_output.verilog, staged.verilog_output.verilog
    assert "stage_core: CoreStages.NONE" in knob_table(base_v, "u_fadd_0")
    assert "stage_core_mul: 0" in knob_table(base_v, "u_fmul_0")
    assert {"stage_core: CoreStages.DECODE", "timing: Timing(latency=2, initiation_interval=1)"} <= set(
        knob_table(staged_v, "u_fadd_0")
    )
    assert {"stage_core_mul: 2", "timing: Timing(latency=3, initiation_interval=1)"} <= set(
        knob_table(staged_v, "u_fmul_0")
    )
    # A configuration is a module of its own; the scaler the user left alone renders the same module in both.
    assert module_of(base_v, "u_fadd_0") != module_of(staged_v, "u_fadd_0")
    assert module_of(base_v, "u_fmul_ilog2_0") == module_of(staged_v, "u_fmul_ilog2_0")


def test_infinity_constants_are_allowed() -> None:
    def overflow(a: float) -> float:
        return a + 1e400

    def hidden_by_fast_math(a: float) -> tuple[float, float, float]:
        t = a + 1e400
        return 0.0 * t, 0.0 / t, t / t

    out = holoso.synthesize(overflow, _ops()).numerical_model.elaborate().run(1.0)[0]
    assert math.isinf(float(out)) and float(out) > 0.0

    folded = holoso.synthesize(hidden_by_fast_math, _ops()).numerical_model.elaborate().run(1.0)
    assert [float(value) for value in folded] == [0.0, 0.0, 1.0]


def test_write_artifacts(tmp_path: Path) -> None:
    result = holoso.synthesize(_kernel, _ops())
    payloads = {
        "_kernel.v": result.verilog_output.verilog,
        "test__kernel.py": result.cocotb_output.testbench,
        "_kernel.html": result.html_output.html,
        "_kernel.pass0.fir": result.frontend_ir[0],
        "_kernel.pass1.fir": result.frontend_ir[1],
    }
    paths = result.write(tmp_path)
    assert paths == {name: tmp_path / name for name in payloads}
    assert {name: path.read_text(encoding="utf-8") for name, path in paths.items()} == payloads


def test_frontend_ir_records_the_passes() -> None:
    """The written documents are the front end's own passes in order, not two prints of one program."""
    result = holoso.synthesize(_kernel, _ops())
    desugared, refined = result.frontend_ir
    # The desugarer knows no types and keeps the source spelling; partial evaluation types the boundary and
    # resolves the operators, so the subtraction has become a negate-and-add pair by the second document.
    assert "fn _kernel(a, b):" in desugared and "a - b" in desugared
    assert "fn _kernel(a: float, b: float):" in refined and "intrinsic fneg(b)" in refined
    # Locations are on, which is the whole point of shipping these next to the RTL.
    assert all(f"# {Path(__file__).name}:" in doc for doc in result.frontend_ir)


def test_accepts_valid_module_name(tmp_path: Path) -> None:
    # The full default-manifest sweep is owned by test_write_artifacts; here only that the explicit name threads in.
    result = holoso.synthesize(_kernel, _ops(), name="good_name")
    assert result.module_name == "good_name"
    assert "good_name.v" in result.write(tmp_path)
    # Keywords are case-sensitive, so a same-spelled non-keyword is a valid name.
    assert holoso.synthesize(_kernel, _ops(), name="Module").module_name == "Module"


def test_generated_testbench_is_valid_python() -> None:
    compile(holoso.synthesize(_kernel, _ops()).cocotb_output.testbench, "<generated-testbench>", "exec")
