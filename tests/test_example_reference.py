"""
Behavioral validation of every compilable example against its ORIGINAL Python execution.

The cosimulation suite (`test_cosim_examples.py`) checks the emitted RTL against the kernel's EMBEDDED numerical
model -- but both descend from the same front-end lowering, so a front-end miscompile poisons the RTL and the model
identically and the bit-for-bit check still passes. That suite proves `RTL == compiler-model`; it cannot prove
`compiler-model == Python semantics`. This module closes that gap: it drives each example's numerical model AND a
fresh plain-Python instance of the same kernel over `reference_vectors()` (the manual sequence then the random draw)
and asserts they agree. Boolean lanes and float lanes without a budget must match bit-for-bit; a lane whose arithmetic
accumulates rounding carries a spec-owned independent `OutputTolerance` (scaled by its own reference magnitude and
growing with the recurrence age for carried state), so a compiler defect cannot loosen its own oracle.
Inputs are quantized into the format first, so the model and the reference see the same operands and only the
per-operation rounding differs.
The per-input format-edge sweep is excluded here -- the model legitimately diverges from float64 at the format extremes
(an operation overflowing to the format's infinity stays finite in float64), which the cosim suite covers instead.

The example specs are shared with the cosimulation suite via `_examples`: the cosim suite drives the full
`raw_vectors()` (manual + random + edges), this suite the `reference_vectors()` subset, over one source of truth.
Each row binds to the reference through the same decomposition the frontend applies to the kernel's own signature
(`_eeloracle.binder`), so a record or ndarray parameter is reassembled from its scalar lanes rather than excluding
its kernel from the harness.
"""

from collections.abc import Callable, Mapping

import pytest

import holoso
from holoso import FloatFormat
from ._examples import SPECS, ExampleSpec, InputVector, OutputTolerance
from ._modelref import default_options, within
from ._refdrive import BoolLane, FloatLane, IntLane, drive

_CASES = [
    pytest.param(spec, spec.formats[0], id=f"{spec.name}-e{spec.formats[0].wexp}m{spec.formats[0].wman}")
    for spec in SPECS
    if spec.reference is not None
]


def _assert_model_matches_reference(
    label: str,
    model: holoso.NumericalSimulator,
    reference: Callable[..., object],
    inputs: tuple[str, ...],
    vectors: list[InputVector],
    fmt: FloatFormat,
    tolerances: Mapping[str, OutputTolerance],
) -> None:
    """
    Boolean and integer lanes must match exactly; a float lane matches bit-for-bit unless the spec granted it a
    budget, which scales by its own reference magnitude and grows with the recurrence age.
    """
    for row in drive(label, model, reference, inputs, vectors, fmt):
        where = f"{label} #{row.age} {row.port}"
        match row:
            case BoolLane(got=got_bool, want=want_bool):
                assert got_bool == want_bool, f"{where}: {got_bool} != {want_bool}"
            case IntLane(got=got_int, want=want_int):
                assert int(got_int) == want_int, f"{where}: {int(got_int)} != {want_int}"
            case FloatLane(got=got_float, want=want):
                got = float(got_float)
                budget = tolerances.get(row.port)
                atol = 0.0 if budget is None else budget.allowance(fmt, want, row.age)
                assert within(got, want, 0.0, atol), f"{where}: {got} vs {want} (atol={atol:g})"


@pytest.mark.parametrize("spec,fmt", _CASES)
def test_example_matches_python_reference(spec: ExampleSpec, fmt: FloatFormat) -> None:
    model = holoso.synthesize(spec.make_kernel(), spec.options(fmt), name=spec.name).numerical_model.elaborate()
    assert spec.reference is not None
    _assert_model_matches_reference(
        spec.name, model, spec.make_kernel(), spec.inputs, spec.reference_vectors(), fmt, spec.reference
    )


class _StateLeafAheadOfComputed:
    def __init__(self) -> None:
        self.acc = 0.0

    def __call__(self, x: float) -> tuple[float, float]:
        self.acc = self.acc + x
        return self.acc, x * 4.0


def test_a_folded_state_leaf_ahead_of_a_computed_leaf_keeps_its_positional_port() -> None:
    """
    The FIRST returned leaf is public state, so it folds into `state_acc`, and the computed leaf behind it keeps its
    positional `out_1` rather than moving up to `out_0`. All values are dyadic, so the comparison is bit-exact.
    """
    fmt = FloatFormat(6, 18)
    model = holoso.synthesize(
        _StateLeafAheadOfComputed().__call__, default_options(fmt), name="state_leaf_first"
    ).numerical_model.elaborate()
    assert [port.name for port in model.outputs] == ["out_1", "state_acc"]
    _assert_model_matches_reference(
        "state_leaf_first",
        model,
        _StateLeafAheadOfComputed().__call__,
        ("x",),
        [{"x": 1.0}, {"x": 2.0}, {"x": -0.5}],
        fmt,
        {},
    )
