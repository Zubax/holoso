"""
Statically-shaped matrix/vector support: the `@` operator, elementwise aggregate arithmetic, transpose, numpy-style
subscripts, jaxtyping-annotated parameters/returns, matrix state, and ndarray module constants. Structure
is checked through the public synthesis artifacts (ports, latency, emitted Verilog, residual
`frontend_ir`); numerical behavior is checked black-box through the public API against numpy executing the very
same kernel. The FMA tests count the firings the emitted microcode lists, since an operator is one module however many
times it fires. The magnitude test alone keeps a MIR population sentinel: its kernel holds both an integer and a float
adder, and the microcode spells their sums alike.
"""

import dataclasses
import math
import operator
import re
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import zkf
from jaxtyping import Float, Float64, Int, Int64

import holoso
from holoso import FAddOptions, FloatFormat
from holoso._eel import lower
from holoso._mir import MirOperation, MirOptions, lower as lower_to_mir

from ._examples import _FUSION_ACCEL_CAL, _FUSION_GYRO_CAL, ImuFusion
from ._modelref import default_mir, default_options, mir_options, hardware_name, unit_roundoff, DEFAULT_UNROLL_MAX_TRIPS
from ._modelref import instantiated_modules
from ._public import instance_count, issues, knob_table, landings, strip_locations
from . import _options as lean

# Wide enough that the model's arithmetic coincides with float64 up to the final rounding, so kernels can be compared
# against their own native numpy execution with a tight tolerance.
_FMT = FloatFormat(11, 52)

GAIN = np.array([[0.5, -0.25], [0.125, 1.0]])
COEFFS = np.array([2.0, -1.0, 0.5])
INT_TAPS = np.array([1, 2, 3])

# ndarray module constants for the self-contained stateful filter kernels below.
PROC_NOISE = np.array([[1.0e-4, 0.0], [0.0, 1.0e-2]])
OBS = np.eye(2)
MEAS_VAR = np.array([4.0e-2, 2.5e-1])
MEAS_COV = np.diag(MEAS_VAR)


class TrackingFilter:
    """
    A self-contained 2-state Kalman-style filter exercising the full matrix feature surface in one stateful kernel:
    matrix/vector parameters and state, ndarray module constants, `@` in every shape, transpose, elementwise scalar
    broadcast, an annotated local, a static row loop, and a shaped return. It is ordinary executable numpy, so its own
    native execution is the reference.
    """

    x: Float64[np.ndarray, "2"]
    P: Float64[np.ndarray, "2 2"]

    def __init__(self) -> None:
        self.x = np.zeros(2)
        self.P = np.eye(2) * 10.0

    def update(self, F: Float64[np.ndarray, "2 2"], z: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        x = F @ self.x
        P = F @ self.P @ F.T + PROC_NOISE
        prediction: Float64[np.ndarray, "2"] = x  # annotated local carrying the a-priori forecast to the return port
        for i in range(2):
            h = OBS[i]
            y = z[i] - h @ x
            s = h @ P @ h + MEAS_VAR[i]  # innovation variance: a runtime scalar divisor
            k = (P @ h) / s
            x = x + k * y
            hp = h @ P
            P = P - np.array([k[0] * hp, k[1] * hp])
        self.x = x
        self.P = P
        return prediction


def _synth(fn: Callable[..., object]) -> holoso.SynthesisResult:
    return holoso.synthesize(fn, default_options(_FMT), name="kernel")


def _sim(fn: Callable[..., object]) -> holoso.NumericalSimulator:
    return _synth(fn).numerical_model.elaborate()


def _run(sim: holoso.NumericalSimulator, *arrays: np.ndarray | float) -> np.ndarray:
    flat: list[float] = []
    for a in arrays:
        flat += [float(a)] if isinstance(a, float) else np.asarray(a, dtype=np.float64).flatten().tolist()
    return np.array([float(v) for v in sim.run(*flat)])


def _assert_python_matches_holoso(
    fn: Callable[..., object], *inputs: np.ndarray | float, options: holoso.Options | None = None
) -> None:
    # Runs the kernel as plain Python and asserts it agrees with Holoso; the Python call also proves the kernel is
    # genuinely valid, runnable Python, so a construct Holoso accepts but Python rejects fails here instead of passing
    # as a spurious "positive" (e.g. `mat + [1, 2]` sneaking into a success test).
    want = np.asarray(fn(*inputs)).flatten()
    sim = holoso.synthesize(fn, options if options is not None else default_options(_FMT), name="kernel")
    got = _run(sim.numerical_model.elaborate(), *inputs)
    assert got.shape == want.shape, fn.__name__
    assert np.allclose(got, want, rtol=1e-9, atol=1e-300), fn.__name__


def _with_operators(options: holoso.Options, **replacements: Any) -> holoso.Options:
    return dataclasses.replace(options, operator=dataclasses.replace(options.operator, **replacements))


_WITH_FFMA = _with_operators(default_options(_FMT), ffma=lean.ffma())

_ADD_STAGES = FAddOptions.CoreStages
_DEEP = _with_operators(
    default_options(_FMT),
    fadd=lean.fadd(stage_core=_ADD_STAGES.DECODE | _ADD_STAGES.ALIGN | _ADD_STAGES.NORMALIZE),
    fmul=lean.fmul(stage_core_mul=2),
    iadds=holoso.IAddsOptions(stage_input=1, stage_output=1),
)
"""
Operators several cycles deep, for the log-depth tests: a chain serializes on the latency, which a tree pays only once
per level; at a latency of one cycle, a lone adder issuing every cycle finishes a chain about as soon as a tree.
"""
_DEEP_WITH_FFMA = _with_operators(
    _DEEP, ffma=lean.ffma(stage_core_mul=2, stage_core_add=_ADD_STAGES.DECODE | _ADD_STAGES.NORMALIZE)
)


def _pinned(fn: Callable[..., object], options: holoso.Options) -> holoso.SynthesisResult:
    """
    A build whose firings are read. The register allocator decides the order in which a commutative firing reads its
    operands, which the microcode spells, so its effort is pinned.
    """
    return holoso.synthesize(fn, dataclasses.replace(options, regalloc_effort=0), name="kernel")


def _issued(result: holoso.SynthesisResult) -> list[str]:
    return sorted(tap for firing in issues(result.verilog_output.verilog) for tap in firing)


def _mnemonic_counts(fn: Callable[..., object], ops: MirOptions) -> dict[str, int]:
    mir = lower_to_mir(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, ops)
    counts: dict[str, int] = {}
    for node in mir.nodes.values():
        if isinstance(node, MirOperation):
            name = hardware_name(node.primitive)
            counts[name] = counts.get(name, 0) + 1
    return counts


# ---------------------------------------------------------------- structure


def test_pep695_type_aliases_in_boundary_annotations() -> None:
    """Aliases unwrap everywhere an annotation is classified: scalar, array, alias-of-alias, nested in a tuple."""
    type Vec2 = Float64[np.ndarray, "2"]
    type Pair = tuple[Vec2, Vec2]
    type Gain = float
    type Renamed = Vec2

    def kernel(v: Renamed, g: Gain) -> Pair:
        return v * g, np.array([v[1], v[0]])

    result = _synth(kernel)
    assert [p.name for p in result.numerical_model.elaborate().inputs] == ["v_0", "v_1", "g"]
    _assert_python_matches_holoso(kernel, np.array([1.5, -2.0]), 3.0)


def test_pep695_alias_void_return() -> None:
    type Unit = None

    class Counter:
        def __init__(self) -> None:
            self.n = 0.0

        def step(self, x: float) -> Unit:
            self.n = self.n + x

    sim = _sim(Counter().step)
    assert [p.name for p in sim.outputs] == ["state_n"]
    assert float(sim.run(2.5)[0]) == 2.5


def test_matmul_shapes_and_port_layout() -> None:
    def mat_vec(a: Float64[np.ndarray, "2 3"], x: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "2"]:
        return a @ x  # type: ignore[no-any-return]

    result = _synth(mat_vec)
    assert [p.name for p in result.input_ports] == [
        "in_a_0_0", "in_a_0_1", "in_a_0_2", "in_a_1_0", "in_a_1_1", "in_a_1_2", "in_x_0", "in_x_1", "in_x_2",
    ]  # fmt: skip
    assert [p.name for p in result.output_ports] == ["out_0", "out_1"]
    a, x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([1.0, 0.0, -1.0])
    got = _run(result.numerical_model.elaborate(), a, x)
    assert np.allclose(got, a @ x, rtol=1e-12, atol=1e-300)

    def vec_mat(x: Float64[np.ndarray, "2"], a: Float64[np.ndarray, "2 3"]) -> Float64[np.ndarray, "3"]:
        return x @ a  # type: ignore[no-any-return]

    assert [p.name for p in _synth(vec_mat).output_ports] == ["out_0", "out_1", "out_2"]

    def dot(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> float:
        return v @ w  # type: ignore[no-any-return]

    assert [p.name for p in _synth(dot).output_ports] == ["out_0"]

    def mat_mat(a: Float64[np.ndarray, "2 3"], b: Float64[np.ndarray, "3 2"]) -> Float64[np.ndarray, "2 2"]:
        return a @ b  # type: ignore[no-any-return]

    assert [p.name for p in _synth(mat_mat).output_ports] == ["out_0_0", "out_0_1", "out_1_0", "out_1_1"]


def test_dot_product_fuses_pairs_of_terms_and_sums_them_as_a_tree() -> None:
    def dot(v: Float64[np.ndarray, "4"], w: Float64[np.ndarray, "4"]) -> float:
        return v @ w  # type: ignore[no-any-return]

    def odd(v: Float64[np.ndarray, "5"], w: Float64[np.ndarray, "5"]) -> float:
        return v @ w  # type: ignore[no-any-return]

    def int_dot(a: int, b: int, c: int, d: int) -> int:
        return np.array([a, b]) @ np.array([c, d])  # type: ignore[no-any-return]

    fused = _pinned(dot, _WITH_FFMA)
    assert _issued(fused) == ["r+r", "r×r", "r×r", "r×r+r", "r×r+r"]
    assert _issued(_pinned(dot, default_options(_FMT))) == ["r+r"] * 3 + ["r×r"] * 4
    assert _issued(_pinned(odd, _WITH_FFMA)) == ["r+r", "r×r", "r×r", "r×r+r", "r×r+r", "r×r+r"]
    integer = _pinned(int_dot, _WITH_FFMA)
    assert _issued(integer) == ["r+r", "r×r", "r×r"]
    assert instance_count(integer.verilog_output.verilog, "imuls") == 1
    assert instance_count(integer.verilog_output.verilog, "iadds") == 1

    residual = strip_locations(fused.frontend_ir[-1])
    assert "    %1: float = intrinsic ffma(v_1, w_1, %0)\n" in residual
    assert "    %3: float = intrinsic ffma(v_3, w_3, %2)\n" in residual
    assert "    %4: float = intrinsic fadd(%1, %3)\n" in residual
    _assert_python_matches_holoso(
        dot, np.array([1.5, -2.0, 0.25, 3.0]), np.array([0.5, 4.0, -8.0, 1.25]), options=_WITH_FFMA
    )
    _assert_python_matches_holoso(
        odd, np.array([1.5, -2.0, 0.25, 3.0, -0.75]), np.array([0.5, 4.0, -8.0, 1.25, 2.0]), options=_WITH_FFMA
    )


def test_a_dot_product_is_log_deep() -> None:
    # It must finish well ahead of the same sum of products folded by hand, with the fused operator and without.
    def tree(v: Float64[np.ndarray, "16"], w: Float64[np.ndarray, "16"]) -> float:
        return v @ w  # type: ignore[no-any-return]

    def chain(v: Float64[np.ndarray, "16"], w: Float64[np.ndarray, "16"]) -> float:
        acc = v[0] * w[0]
        for k in range(1, 16):
            acc = math.fma(v[k], w[k], acc)
        return float(acc)

    # Without the fused operator the tree gains less: the sixteen products still leave one multiplier a cycle apart,
    # which the tree cannot shorten. The figures are (tree, chain) minimum latencies.
    for options, expected in ((_DEEP_WITH_FFMA, (34, 96)), (_DEEP, (41, 82))):
        tree_result = holoso.synthesize(tree, options, name="tree")
        assert "timing: Timing(latency=4, initiation_interval=1)" in knob_table(
            tree_result.verilog_output.verilog, "u_fadd_0"
        )
        assert (tree_result.latency[0], holoso.synthesize(chain, options, name="chain").latency[0]) == expected


def test_a_dot_product_is_fused_where_the_same_sum_written_apart_is_not() -> None:
    # The dot product's steps are `math.fma` spelled out: a product something else reads takes its own multiplication.
    def observed(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> tuple[float, float, float]:
        return v @ w, v[0] * w[0], v[1] * w[1]

    def spelled(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> tuple[float, float, float]:
        return math.fma(v[2], w[2], math.fma(v[1], w[1], v[0] * w[0])), v[0] * w[0], v[1] * w[1]

    def apart(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> tuple[float, float, float]:
        return v[0] * w[0] + v[1] * w[1] + v[2] * w[2], v[0] * w[0], v[1] * w[1]

    observed_result = _pinned(observed, _WITH_FFMA)
    assert _issued(observed_result) == ["r×r", "r×r", "r×r+r", "r×r+r"]
    assert _issued(_pinned(apart, _WITH_FFMA)) == ["r+r", "r+r", "r×r", "r×r", "r×r"]
    observed_sim = observed_result.numerical_model.elaborate()
    spelled_sim = holoso.synthesize(spelled, _WITH_FFMA, name="spelled").numerical_model.elaborate()
    rng = np.random.default_rng(7)
    for _ in range(50):
        v, w = rng.uniform(-8.0, 8.0, 3), rng.uniform(-8.0, 8.0, 3)
        assert np.array_equal(_run(observed_sim, v, w), _run(spelled_sim, v, w)), (v, w)


def test_a_degrading_coefficient_of_a_dot_product_takes_the_scaler_with_ffma() -> None:
    def dot(v: Float64[np.ndarray, "3"]) -> float:
        return np.array([1.0, 1e-10, 3.0]) @ v  # type: ignore[no-any-return]

    # 1e-10 is below what this format holds, so its exponent moves onto the other factor through the scaler, which is
    # exact, and the product by its significand stays fused; left as one constant, the kernel would be refused.
    fmt = FloatFormat(6, 18)
    options = _with_operators(default_options(fmt), ffma=lean.ffma())
    result = _pinned(dot, options)
    assert _issued(result) == ["r×2^c", "r×c+r", "r×c+r"]
    built = result.numerical_model.elaborate()

    fma = zkf.Fma(fmt=fmt, wmultiplier=lean.WMULTIPLIER)
    fraction, exponent = math.frexp(1e-10)
    for v0, v1, v2 in ((1.0, 2.0e9, 3.0), (-0.5, 7.0e10, 0.25)):
        scaled = fmt.encode(math.ldexp(float(fmt.encode(v1)), exponent - 1))
        inner = fma.evaluate(fmt.encode(2.0 * fraction), scaled, fmt.encode(v0))
        (got,) = built.run(v0, v1, v2)
        assert isinstance(got, holoso.FloatValue)
        assert got.bits == fma.evaluate(fmt.encode(3.0), fmt.encode(v2), inner).bits, (v0, v1, v2)


def test_a_term_cancels_across_a_constant_dot_product_with_ffma() -> None:
    def cancelling(x: Float64[np.ndarray, "2"]) -> float:
        return (np.array([[1.0, 1e-3], [0.0, 1.0]]) @ x - x)[0]  # type: ignore[no-any-return]

    # `x[0]` cancels across the dot product and the subtraction, leaving the one product. Left fused, the sum would
    # round `x[0] + 1e-3*x[1]` to the digits of `x[0]` and answer 0.0009765625 here.
    binary32 = _with_operators(default_options(FloatFormat(8, 24)), ffma=lean.ffma())
    result = _pinned(cancelling, binary32)
    assert _issued(result) == ["r×c"]
    model = result.numerical_model.elaborate()
    assert _run(model, np.array([1000.0, 1.0]))[0] == float(np.float32(1e-3))


def test_transpose_structure() -> None:
    def t(m: Float64[np.ndarray, "2 3"]) -> Float64[np.ndarray, "3 2"]:
        return m.T

    result = _synth(t)
    assert [p.name for p in result.output_ports] == ["out_0_0", "out_0_1", "out_1_0", "out_1_1", "out_2_0", "out_2_1"]
    # A pure reindexing: no hardware at all -- no operator instance, nothing landing, every output a register as it is
    # -- at the combinational latency.
    assert result.latency == (1, 1)
    verilog = result.verilog_output.verilog
    assert not instantiated_modules(result)
    assert landings(verilog) == []
    taps = dict(re.findall(r"^assign (out_\w+) = (.*);$", verilog, re.MULTILINE))
    assert all(re.fullmatch(r"regs\[\d+\]", taps[port.name]) for port in result.output_ports), taps
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.array_equal(_run(result.numerical_model.elaborate(), m), m.T.flatten())

    def vector_identity(v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return v.T

    result_v = _synth(vector_identity)
    assert [p.name for p in result_v.output_ports] == ["out_0", "out_1"]
    assert np.array_equal(_run(result_v.numerical_model.elaborate(), np.array([1.0, -2.0])), [1.0, -2.0])


def test_state_attributes_named_shape_and_ndim_shadow_the_shape_queries() -> None:
    # `.shape`/`.ndim` on the instance keep Python's own attribute-resolution priority, exactly as `.T` does:
    # they are state reads, not compile-time shape queries.
    @dataclasses.dataclass
    class Holder:
        shape: float
        ndim: float
        T: float

        def step(self, a: float) -> float:
            self.shape = self.shape + a
            self.ndim = self.ndim * 2.0
            self.T = self.T - a
            return self.shape + self.ndim + self.T

    # The reset snapshot is read at synthesis time, so the reference instance must stay untouched until then.
    sim = _sim(Holder(0.5, 1.0, 2.0).step)
    assert [p.name for p in sim.outputs] == ["out_0", "state_T", "state_ndim", "state_shape"]
    reference = Holder(0.5, 1.0, 2.0)
    for a in (0.25, -1.5, 3.0):
        want = reference.step(a)
        returned, state_t, state_ndim, state_shape = _run(sim, a)
        assert returned == pytest.approx(want)
        assert (state_shape, state_ndim, state_t) == pytest.approx((reference.shape, reference.ndim, reference.T))


def test_numpy_subscripts() -> None:
    def picks(m: Float64[np.ndarray, "2 3"]) -> tuple[float, float, float, float]:
        column = m[:, 2]
        return m[0, 1], m[1][2], column[0], m[1:, 0][0]

    result = _synth(picks)
    assert [p.name for p in result.output_ports] == ["out_0", "out_1", "out_2", "out_3"]
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.array_equal(_run(result.numerical_model.elaborate(), m), np.asarray(picks(m)))


def test_wide_float_dtype_annotation_is_accepted() -> None:
    def f(v: Float[np.ndarray, "2"]) -> float:
        return v[0] + v[1]  # type: ignore[no-any-return]

    assert [p.name for p in _synth(f).input_ports] == ["in_v_0", "in_v_1"]


def test_ndarray_constant_element_folds_in_static_position() -> None:
    # An ndarray-constant element is statically known, so it must fold a branch condition (and serve as a static index)
    # exactly as it folds in value position -- otherwise the branch reads as dynamic and a single-arm return is
    # wrongly rejected.
    def gated(a: float) -> float:
        if _GATE_CONST[1] > 0.0:  # statically true
            return a * 2.0
        return a  # statically dead

    sim = _sim(gated)
    assert float(sim.run(3.0)[0]) == 6.0

    def indexed(v: Float64[np.ndarray, "3"]) -> float:
        return v[_INDEX_CONST[0]]  # type: ignore[no-any-return]  # constant int-array element as a static index

    assert float(_sim(indexed).run(1.0, 2.0, 3.0)[0]) == 3.0  # _INDEX_CONST[0] == 2, so the pick is v[2]

    def chained(a: float) -> float:
        if _GATE_CONST2[0][1] > 0.0:  # chained indexing of a 2-D constant, statically true
            return a * 2.0
        return a

    assert float(_sim(chained).run(3.0)[0]) == 6.0


def test_readonly_ndarray_attribute_element_folds_a_branch() -> None:
    # Regression: a read-only ndarray instance attribute's element must fold a static branch, exactly as a module
    # constant does -- otherwise the guarded write reads as dynamic and wrongly becomes a spurious persistent state slot
    # (changing the synthesized interface).
    @dataclasses.dataclass
    class Filter:
        gain: np.ndarray  # read-only 2-D configuration, never assigned in the method

        def step(self, a: float) -> float:
            out = a
            if self.gain[0, 1] < 0.0:
                out = a * 2.0
            return out

    # A guard read at run time would need the comparator; a folded one leaves only the arm it takes.
    for gain, modules, want in (([[0.0, 1.0]], set(), 3.0), ([[0.0, -1.0]], {"mul_ilog2"}, 6.0)):
        result = holoso.synthesize(Filter(np.array(gain)).step, default_options(_FMT), name="kernel")
        assert instantiated_modules(result) == modules, gain
        assert [float(v) for v in result.numerical_model.elaborate().run(3.0)] == [want], gain


def test_sliced_and_transposed_constant_folds_in_static_position() -> None:
    # Regression: the static evaluator must fold every constant-array operation the value lowerer supports -- including
    # slicing and transpose -- or a statically-known guard reads as dynamic and creates a spurious state slot, which
    # the public attribute `y` would surface as a `state_y` port.
    @dataclasses.dataclass
    class WithSlice:
        y: float

        def step(self, a: float) -> float:
            if _GATE_CONST[0:2][1] > 0.0:  # statically true
                return a * 2.0
            self.y = a  # statically dead
            return self.y

    with_slice = _synth(WithSlice(0.0).step)
    assert [port.name for port in with_slice.output_ports] == ["out_0"]
    assert float(with_slice.numerical_model.elaborate().run(3.0)[0]) == 6.0

    @dataclasses.dataclass
    class WithTranspose:
        y: float

        def step(self, a: float) -> float:
            if _GATE_CONST2.T[1, 0] < 0.0:  # _GATE_CONST2.T[1, 0] == _GATE_CONST2[0, 1] == 1.0, statically false
                self.y = a  # statically dead
            return a

    with_transpose = _synth(WithTranspose(0.0).step)
    assert [port.name for port in with_transpose.output_ports] == ["out_0"]
    assert float(with_transpose.numerical_model.elaborate().run(3.0)[0]) == 3.0

    @dataclasses.dataclass
    class WithFlatten:
        y: float

        def step(self, a: float) -> float:
            if _GATE_CONST2.flatten()[1] > 0.0:  # flatten()[1] == 1.0, statically true
                return a * 2.0
            self.y = a  # statically dead
            return self.y

    with_flatten = _synth(WithFlatten(0.0).step)
    assert [port.name for port in with_flatten.output_ports] == ["out_0"]
    assert float(with_flatten.numerical_model.elaborate().run(3.0)[0]) == 6.0

    def via_identity(a: float) -> float:
        if np.asarray(_GATE_CONST2)[0, 1] > 0.0:  # array-identity wrapper then index, statically true
            return a * 2.0
        return a

    assert float(_sim(via_identity).run(3.0)[0]) == 6.0


def test_transpose_of_matrix_state_attribute() -> None:
    # Coverage: `self.P.T` transposes state (the chained case of the `.T`-vs-`self.T` resolution), distinct from
    # the `self.T` state-read carve-out.
    @dataclasses.dataclass
    class Holder:
        P: Float64[np.ndarray, "2 2"]

        def step(self, s: float) -> Float64[np.ndarray, "2 2"]:
            return self.P.T * s

    sim = holoso.synthesize(
        Holder(np.array([[1.0, 2.0], [3.0, 4.0]])).step, default_options(_FMT), name="pt"
    ).numerical_model.elaborate()
    got = _run(sim, 2.0).reshape(2, 2)
    assert np.allclose(got, np.array([[1.0, 2.0], [3.0, 4.0]]).T * 2.0)


def test_unary_plus_is_identity_on_floats() -> None:
    def floats(v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return +v

    result = _synth(floats)
    assert [p.name for p in result.output_ports] == ["out_0", "out_1"]
    assert np.array_equal(_run(result.numerical_model.elaborate(), np.array([1.5, -2.0])), [1.5, -2.0])


_GATE_CONST = np.array([0.0, 1.0])
_GATE_CONST2 = np.array([[0.0, 1.0], [1.0, 0.0]])
_INDEX_CONST = np.array([2, 0, 1])


# ---------------------------------------------------------------- behavior (model vs numpy)


def test_matmul_matches_numpy() -> None:
    def transform(a: Float64[np.ndarray, "3 3"], x: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return a @ x  # type: ignore[no-any-return]

    def chained(
        a: Float64[np.ndarray, "2 3"], b: Float64[np.ndarray, "3 3"], x: Float64[np.ndarray, "3"]
    ) -> Float64[np.ndarray, "2"]:
        return a @ b @ x  # type: ignore[no-any-return]

    def row_form(x: Float64[np.ndarray, "3"], a: Float64[np.ndarray, "3 2"]) -> Float64[np.ndarray, "2"]:
        return x @ a  # type: ignore[no-any-return]

    def dot(v: Float64[np.ndarray, "4"], w: Float64[np.ndarray, "4"]) -> float:
        return v @ w  # type: ignore[no-any-return]

    def quadratic_form(m: Float64[np.ndarray, "2 2"], v: Float64[np.ndarray, "2"]) -> float:
        return v @ m @ v  # type: ignore[no-any-return]

    def gram(a: Float64[np.ndarray, "2 3"]) -> Float64[np.ndarray, "3 3"]:
        return a.T @ a  # type: ignore[no-any-return]

    rng = np.random.default_rng(0xA11CE)
    cases: list[tuple[Callable[..., object], list[np.ndarray]]] = [
        (transform, [rng.normal(size=(3, 3)), rng.normal(size=3)]),
        (chained, [rng.normal(size=(2, 3)), rng.normal(size=(3, 3)), rng.normal(size=3)]),
        (row_form, [rng.normal(size=3), rng.normal(size=(3, 2))]),
        (dot, [rng.normal(size=4), rng.normal(size=4)]),
        (quadratic_form, [rng.normal(size=(2, 2)), rng.normal(size=2)]),
        (gram, [rng.normal(size=(2, 3))]),
    ]
    for fn, arrays in cases:
        got = _run(_sim(fn), *arrays)
        want = np.asarray(fn(*arrays)).flatten()
        assert np.allclose(got, want, rtol=1e-12, atol=1e-300), fn.__name__


def test_np_array_factory_converts_list_and_matches_numpy() -> None:
    # np.array([...]) converts a Python list/tuple into a numpy array on which arithmetic, the matrix product, and
    # elementwise combination with another array are all defined; the results match numpy executing the same kernel.
    def vec_add(a: float, b: float, c: float, d: float) -> Float64[np.ndarray, "2"]:
        return np.array([a, b]) + np.array([c, d])  # type: ignore[no-any-return]

    def dot(a: float, b: float, c: float, d: float) -> float:
        return np.array([a, b]) @ np.array([c, d])  # type: ignore[no-any-return]

    def mat_minus_rows(m: Float64[np.ndarray, "2 2"], a: float, b: float) -> Float64[np.ndarray, "2 2"]:
        row = np.array([a, b])
        return m - np.array([row, row])  # type: ignore[no-any-return]

    a, b, c, d = 1.5, -2.0, 0.25, 3.0
    assert np.allclose(_run(_sim(vec_add), a, b, c, d), vec_add(a, b, c, d), rtol=1e-12, atol=1e-300)
    assert np.allclose(_run(_sim(dot), a, b, c, d), np.asarray(dot(a, b, c, d)), rtol=1e-12, atol=1e-300)

    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(_run(_sim(mat_minus_rows), m, a, b), np.asarray(mat_minus_rows(m, a, b)).flatten(), rtol=1e-12)


def test_numpy_unary_functions_map_over_an_array() -> None:
    # numpy applies a unary ufunc elementwise, so the kernel must too, in every rank and against numpy itself.
    def folded(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 2"]:
        return np.sqrt(np.abs(m)) - np.abs(m) / 2.0

    def mixed(v: Float64[np.ndarray, "3"], s: float) -> Float64[np.ndarray, "3"]:
        return np.sign(v) * np.sqrt(s)  # type: ignore[no-any-return]  # an elementwise and a scalar call, one entry

    _assert_python_matches_holoso(folded, np.array([[0.5, -1.0], [2.0, -0.25]]))
    _assert_python_matches_holoso(mixed, np.array([-2.0, 0.0, 3.0]), 16.0)


def test_operators_and_their_spellings_map_over_arrays() -> None:
    rng = np.random.default_rng(0xA11)
    v, w, m = rng.uniform(0.5, 2.0, 3), rng.uniform(-2.0, 2.0, 3), rng.uniform(-3.0, 3.0, (2, 2))

    def products(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        product = np.multiply(v, w) + np.multiply(v, 2.0)
        return product + operator.truediv(v, 4.0) - operator.neg(w)  # type: ignore[no-any-return]

    def reflected(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 2"]:
        # A scalar on the left of a non-commutative operator.
        return np.subtract(10.0, m) + np.square(m)  # type: ignore[no-any-return]

    def powers(v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        # One lowering per call, chosen by the scalar exponent: a chain, the square root, and the reciprocal.
        return v**2 + v**0.5 + np.power(v, -1) + np.float_power(v, 3)  # type: ignore[no-any-return]

    def extrema(v: Float64[np.ndarray, "3"], w: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return np.minimum(v, w) - np.maximum(-1.0, w) + np.hypot(v, w) * np.prod(v)  # type: ignore[no-any-return]

    _assert_python_matches_holoso(products, v, w)
    _assert_python_matches_holoso(powers, v)
    _assert_python_matches_holoso(reflected, m)
    _assert_python_matches_holoso(extrema, v, w, options=default_options(_FMT))

    def integers(a: Int64[np.ndarray, "3"], k: Int64[np.ndarray, "3"]) -> Int64[np.ndarray, "27"]:
        # np.bitwise_count maps over an array where the `int` method it shares a meaning with reads one scalar.
        return np.concatenate([a // 2, a % 3, a << 1, a >> 1, a & k, a | k, a ^ k, ~a, np.bitwise_count(a)])

    def in_place(a: Int64[np.ndarray, "3"], k: Int64[np.ndarray, "3"]) -> Int64[np.ndarray, "3"]:
        u = np.array(a)
        u //= 2
        u %= 5
        u <<= 1
        u &= k
        u ^= np.bitwise_or(a, 1)
        return u

    a, k = np.array([-7, 12, 5]), np.array([6, -3, 9])
    for kernel in (integers, in_place):
        sim = holoso.synthesize(kernel, default_options(_FMT), name="kernel").numerical_model.elaborate()
        got = sim.run(*a.tolist(), *k.tolist())
        assert [float(x) for x in got] == np.asarray(kernel(a, k), dtype=np.float64).tolist(), kernel.__name__


def test_an_elementwise_result_leaves_its_operands_mutable() -> None:
    def kernel(v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        u = np.array(v)
        c = u * u
        u[0] = 5.0
        d = np.multiply(u, u)
        u[1] = 6.0
        e = np.minimum(u, 1.0)
        u[2] = 7.0
        return c + d + e + u  # type: ignore[no-any-return]

    options = default_options(_FMT)
    _assert_python_matches_holoso(kernel, np.array([0.5, -1.5, 2.0]), options=options)


def test_elementwise_and_globals_match_numpy() -> None:
    def kernel(x: Float64[np.ndarray, "2"], s: float) -> Float64[np.ndarray, "2"]:
        y = GAIN @ (x + COEFFS[0:2]) - x / 4.0
        return (y * s + GAIN[1]) @ GAIN  # type: ignore[no-any-return]

    rng = np.random.default_rng(0xB0B)
    x, s = rng.normal(size=2), float(rng.normal())
    got = _run(_sim(kernel), x, s)
    assert np.allclose(got, np.asarray(kernel(x, s)), rtol=1e-12, atol=1e-300)


def test_integer_dtype_module_constant_folds_to_floats() -> None:
    def kernel(v: Float64[np.ndarray, "3"]) -> float:
        return v @ INT_TAPS  # type: ignore[no-any-return]

    v = np.array([0.5, -1.5, 2.0])
    got = _run(_sim(kernel), v)
    assert got[0] == float(v @ INT_TAPS)


def test_stateful_kalman_style_filter_matches_numpy_across_transactions() -> None:
    # Locks in the whole matrix feature surface composed in one stateful kernel across transactions: matrix/vector
    # parameters and carried state, ndarray module constants, `@` in every shape with transpose, elementwise scalar
    # broadcast, an annotated local, a static row loop, a shaped return, and the runtime-divisor Kalman gain.
    sim = holoso.synthesize(TrackingFilter().update, default_options(_FMT), name="tracker").numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == [
        "out_0", "out_1", "state_P_0_0", "state_P_0_1", "state_P_1_0", "state_P_1_1", "state_x_0", "state_x_1",
    ]  # fmt: skip
    reference = TrackingFilter()
    rng = np.random.default_rng(0xF117E5)
    F = np.array([[1.0, 0.1], [0.0, 1.0]])
    for step in range(6):
        z = np.array([float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))])
        got = _run(sim, F, z)
        prediction = reference.update(F, z)
        want = np.array([float(v) for v in (*prediction, *reference.P.flatten(), *reference.x)])
        assert np.all(np.isfinite(want))
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12), step


def _fusion_options(fmt: FloatFormat, ffma: bool) -> holoso.Options:
    options = default_options(fmt)
    operator = dataclasses.replace(options.operator, ffma=lean.ffma() if ffma else None)
    return dataclasses.replace(options, operator=operator)


def _drive_fusion(model: holoso.NumericalSimulator, row: list[float]) -> dict[str, float]:
    return {port.name: float(value) for port, value in zip(model.outputs, model.run(*row), strict=True)}


@pytest.mark.parametrize("ffma", [False, True], ids=["plain", "ffma"])
def test_imu_fusion_example_matches_python(ffma: bool) -> None:
    # The bundled fusion example must agree with its own plain-numpy execution across carried-state transactions,
    # on both datapaths the synth matrix ships: without the fused operator and with it (which changes only the
    # rounding). Rows exercise both gate arms, the clip latch, and the first-sample branch.
    fmt = FloatFormat(8, 36)
    model = holoso.synthesize(
        ImuFusion().update, _fusion_options(fmt, ffma), name="imu_fusion_lockstep"
    ).numerical_model.elaborate()
    reference = ImuFusion()
    inv_g = np.linalg.inv(_FUSION_GYRO_CAL)
    inv_a = np.linalg.inv(_FUSION_ACCEL_CAL)
    cal = [float(v) for v in (*_FUSION_GYRO_CAL.flatten(), *_FUSION_ACCEL_CAL.flatten())]
    temp_bias = reference.temp_model @ np.array([1.0, 25.0, 625.0])
    rng = np.random.default_rng(0xF0510)
    for age in range(60):
        rate = rng.uniform(-1.0, 1.0, 3)
        accel = np.array([0.0, 0.0, 9.80665]) + rng.uniform(-0.3, 0.3, 3)
        if age % 9 == 4:
            accel = accel * 4.0  # decisively out of band: the reject arm must track too
        if age == 30:
            rate = np.array([40.0, 0.0, 0.0])  # trips the sticky clip latch for the rest of the run
        row = [float(fmt.encode(float(v))) for v in (*(inv_g @ (rate + temp_bias)), *(inv_a @ accel), *cal, 25.0, 0.05)]
        got = _drive_fusion(model, row)
        want, want_valid = reference.update(
            np.array(row[:3]),
            np.array(row[3:6]),
            np.array(row[6:15]).reshape(3, 3),
            np.array(row[15:24]).reshape(3, 3),
            row[24],
            row[25],
        )
        assert bool(got["out_1"]) == bool(want_valid) and bool(got["state_gyro_clip"]) == reference.gyro_clip, age
        for name, value in (
            *((f"out_0_{k}", want[k]) for k in range(3)),
            *((f"state_bias_{k}", reference.bias[k]) for k in range(3)),
            *((f"state_attitude_{k}", reference.attitude[k]) for k in range(4)),
        ):
            assert abs(got[name] - float(value)) < 1e-8, (age, name, got[name], value)
    assert bool(got["state_gyro_clip"])


# ---------------------------------------------------------------- linear algebra library functions


def test_operators_are_the_library_functions() -> None:
    # Two keys on one entry, so an operator and its spelled call give byte-identical Verilog under one module name --
    # identical RTL, not merely identical values.
    def with_operators(a: Float64[np.ndarray, "2 3"], b: Float64[np.ndarray, "2 3"]) -> Float64[np.ndarray, "2 2"]:
        return a @ b.T  # type: ignore[no-any-return]

    def with_calls(a: Float64[np.ndarray, "2 3"], b: Float64[np.ndarray, "2 3"]) -> Float64[np.ndarray, "2 2"]:
        return np.matmul(a, np.transpose(b))  # type: ignore[no-any-return]

    spelled = [_synth(k).verilog_output.verilog for k in (with_operators, with_calls)]
    assert spelled[0] == spelled[1]
    _assert_python_matches_holoso(
        with_operators, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([[0.5, -1.0, 2.0], [3.0, -2.0, 0.25]])
    )


def test_np_trace_and_np_outer() -> None:
    def tr(m: Float64[np.ndarray, "3 3"]) -> float:
        return np.trace(m)  # type: ignore[no-any-return]

    result = _synth(tr)
    assert [p.name for p in result.output_ports] == ["out_0"]
    assert instantiated_modules(result) == {"add"}  # a sum of the diagonal, no multiplies
    m = (2.0 ** np.arange(9)).reshape(3, 3)  # every walk other than the diagonal sums to another number
    assert _run(result.numerical_model.elaborate(), m)[0] == np.trace(m)

    def outer(u: Float64[np.ndarray, "2"], v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "2 3"]:
        return np.outer(u, v)

    result_o = _synth(outer)
    assert instantiated_modules(result_o) == {"mul"}  # products only, no sums
    u, w = np.array([1.0, -2.0]), np.array([0.5, 3.0, -1.0])
    assert np.array_equal(_run(result_o.numerical_model.elaborate(), u, w), np.outer(u, w).flatten())


def test_a_rectangular_trace_walks_the_diagonal_of_the_shorter_side() -> None:
    def wide(m: Float64[np.ndarray, "2 3"]) -> float:
        return np.trace(m) + np.linalg.trace(m)  # type: ignore[no-any-return]

    def tall(m: Float64[np.ndarray, "3 2"]) -> float:
        return m.trace()  # type: ignore[no-any-return]

    m = (2.0 ** np.arange(6)).reshape(2, 3)  # every walk other than the diagonal sums to another number
    _assert_python_matches_holoso(wide, m)
    _assert_python_matches_holoso(tall, m.T.copy())


def test_np_outer_flattens_its_operands() -> None:
    def of_a_matrix(m: Float64[np.ndarray, "2 2"], v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "4 3"]:
        return np.outer(m, v)

    def into_a_matrix(m: Float64[np.ndarray, "2 2"], v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3 4"]:
        return np.outer(v, m)

    def of_a_scalar(x: float, v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "1 3"]:
        return np.outer(x, v)

    def of_two_scalars(x: float, y: float) -> Float64[np.ndarray, "1 1"]:
        return np.outer(x, y)

    m, v = np.array([[1.0, -2.0], [0.5, 4.0]]), np.array([0.5, 3.0, -1.0])
    _assert_python_matches_holoso(of_a_matrix, m, v)
    _assert_python_matches_holoso(into_a_matrix, m, v)
    _assert_python_matches_holoso(of_a_scalar, 2.5, v)
    _assert_python_matches_holoso(of_two_scalars, 2.5, -4.0)


def test_np_dot_multiplies_by_a_scalar() -> None:
    def scaled(x: float, v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return np.dot(x, v) + v.dot(x)  # type: ignore[no-any-return]

    def scaled_matrix(m: Float64[np.ndarray, "2 2"], x: float) -> Float64[np.ndarray, "2 2"]:
        return np.dot(m, x)  # type: ignore[no-any-return]

    def of_two_scalars(x: float, y: float) -> float:
        return np.dot(x, y)  # type: ignore[no-any-return]

    def of_two_arrays(m: Float64[np.ndarray, "2 2"], v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return np.dot(m, v) + m.dot(v) * np.dot(v, v)  # type: ignore[no-any-return]

    m, v = np.array([[1.0, -2.0], [0.5, 4.0]]), np.array([0.5, 3.0, -1.0])
    _assert_python_matches_holoso(scaled, 2.5, v)
    _assert_python_matches_holoso(scaled_matrix, m, -1.5)
    _assert_python_matches_holoso(of_two_scalars, 2.5, -4.0)
    _assert_python_matches_holoso(of_two_arrays, m, v[:2].copy())
    assert instantiated_modules(_synth(scaled)) == {"mul", "mul_ilog2"}  # one product per element, then doubled


# ---------------------------------------------------------------- whole-array reductions


def test_float_extrema_reductions_across_spellings() -> None:
    def extrema(v: Float64[np.ndarray, "4"]) -> tuple[float, float, float, float, float, float]:
        return (
            float(np.max(v)),
            float(np.amax(v)),
            float(v.max()),
            float(np.min(v)),
            float(np.amin(v)),
            float(v.min()),
        )

    options = default_options(_FMT)
    for vec in (np.array([1.5, -2.0, 8.25, 0.5]), np.array([-1.0, -1.0, -3.5, -0.25])):
        _assert_python_matches_holoso(extrema, vec, options=options)
    # The extrema must reach the comparator's sort, not a compare/select fallback.
    verilog = holoso.synthesize(extrema, options, name="kernel").verilog_output.verilog
    assert {tap for firing in issues(verilog) for tap in firing} == {"max(r,r)", "min(r,r)"}


def test_sum_and_mean_reductions_across_spellings() -> None:
    def sums(m: Float64[np.ndarray, "2 3"], v: Float64[np.ndarray, "3"]) -> tuple[float, float, float, float]:
        return float(np.sum(v)), float(m.sum()), float(np.mean(m)), float(v.mean())

    _assert_python_matches_holoso(sums, np.array([[1.5, -2.0, 0.25], [4.0, 0.5, -1.0]]), np.array([0.5, -1.25, 3.0]))


def test_reductions_of_a_single_element_array() -> None:
    # Invisible to the plain-Python stubs: numpy permits the empty slice the compiled frontend refuses.
    def single(v: Float64[np.ndarray, "1"]) -> tuple[float, float, float, float]:
        return float(np.sum(v)), float(np.mean(v)), float(np.min(v)), float(np.max(v))

    _assert_python_matches_holoso(single, np.array([-2.75]))


def test_integer_reductions_preserve_the_family() -> None:
    def kernel(a: int, b: int, c: int) -> tuple[int, int, int]:
        v = np.array([a, b, c])
        return np.sum(v), np.min(v), v.max()

    sim = _synth(kernel).numerical_model.elaborate()
    for vec in ((3, -7, 5), (0, 0, 0), (-2, 9, 9)):
        got = [value for value in sim.run(*vec) if isinstance(value, holoso.IntValue)]
        assert len(got) == 3, "every output port carries the integer family"
        assert [int(value) for value in got] == [sum(vec), min(vec), max(vec)]


def test_integer_mean_promotes_before_accumulating() -> None:
    # The elements' integer partial sum saturates the machine word, so a mean that failed to promote first
    # would answer ~33% low.
    def kernel(a: int, b: int, c: int) -> tuple[float, float]:
        return float(np.mean(np.array([a, b, c]))), float(np.mean(a))

    options = _with_operators(default_options(_FMT), ffromint=lean.ffromint())
    sim = holoso.synthesize(kernel, options, name="kernel").numerical_model.elaborate()
    huge = 2**61  # in range of the settled 63-bit word, while 3*huge is not
    got = [float(value) for value in sim.run(huge, huge, huge)]
    assert got == [pytest.approx(float(huge), rel=1e-12), float(huge)]  # a railed accumulator would be ~33% off
    assert [float(value) for value in sim.run(3, -7, 5)] == [pytest.approx((3 - 7 + 5) / 3, rel=1e-12), 3.0]


def test_zero_d_reductions_follow_numpy() -> None:
    # Free-function reductions accept scalars as numpy does; the extrema preserve even a bool operand.
    def kernel(x: float, n: int, flag: bool) -> tuple[float, int, float, float, bool]:
        return np.sum(x), np.sum(n), np.mean(x), np.min(x), np.max(flag)  # type: ignore[return-value]

    sim = _synth(kernel).numerical_model.elaborate()
    for flag in (True, False):
        got = sim.run(2.5, 7, flag)
        assert [type(value) for value in got] == [
            holoso.FloatValue,
            holoso.IntValue,
            holoso.FloatValue,
            holoso.FloatValue,
            bool,
        ]
        assert [float(got[0]), int(got[1]), float(got[2]), float(got[3]), got[4]] == [2.5, 7, 2.5, 2.5, flag]


def test_an_explicit_ndarray_descriptor_call_takes_an_array_receiver() -> None:
    def bound(v: Float64[np.ndarray, "3"]) -> float:
        return float(np.ndarray.sum(v))

    _assert_python_matches_holoso(bound, np.array([1.5, -0.25, 2.0]))


def test_reductions_are_independent_of_the_unroll_threshold() -> None:
    def kernel(v: Float64[np.ndarray, "3"]) -> float:
        return float(np.sum(v))

    def dot(v: Float64[np.ndarray, "5"]) -> float:
        return v @ v  # type: ignore[no-any-return]

    def trace(m: Float64[np.ndarray, "3 3"]) -> float:
        return float(np.trace(m))

    options = dataclasses.replace(default_options(_FMT), unroll_max_trips=0)
    _assert_python_matches_holoso(kernel, np.array([1.25, -0.5, 3.0]), options=options)
    _assert_python_matches_holoso(dot, np.array([1.25, -0.5, 3.0, 0.75, -2.0]), options=options)
    _assert_python_matches_holoso(
        trace, np.array([[1.25, -0.5, 3.0], [0.5, 2.0, -1.0], [4.0, 0.25, -3.5]]), options=options
    )


def test_reductions_are_log_deep() -> None:
    # A whole-array reduction finishes well ahead of an explicit left fold over the same elements: the fold
    # serializes on the operator's latency, the reduction on its logarithm. The compiler does not reassociate, so a
    # fold the source wrote stays a chain in both families. The figures are (tree, chain) minimum latencies.
    def int_tree(v: Int[np.ndarray, "16"]) -> int:
        return np.sum(v)  # type: ignore[no-any-return]

    def int_chain(v: Int[np.ndarray, "16"]) -> int:
        acc = v[0]
        for x in v[1:]:
            acc = acc + x
        return acc  # type: ignore[no-any-return]

    def float_tree(v: Float64[np.ndarray, "16"]) -> float:
        return float(np.sum(v))

    def float_chain(v: Float64[np.ndarray, "16"]) -> float:
        acc = v[0]
        for x in v[1:]:
            acc = acc + x
        return float(acc)

    def trace_tree(m: Float64[np.ndarray, "8 8"]) -> float:
        return float(np.trace(m))

    def trace_chain(m: Float64[np.ndarray, "8 8"]) -> float:
        acc = m[0, 0]
        for i in range(1, 8):
            acc = acc + m[i, i]
        return float(acc)

    def min_latency(fn: Callable[..., object]) -> int:
        return holoso.synthesize(fn, _DEEP, name="kernel").latency[0]

    chain = holoso.synthesize(float_chain, _DEEP, name="kernel").verilog_output.verilog
    assert "timing: Timing(latency=4, initiation_interval=1)" in knob_table(chain, "u_fadd_0")
    assert (min_latency(int_tree), min_latency(int_chain)) == (22, 47)
    assert (min_latency(float_tree), min_latency(float_chain)) == (29, 77)
    assert (min_latency(trace_tree), min_latency(trace_chain)) == (20, 37)  # eight terms: three levels against seven


# ---------------------------------------------------------------- reshape and dtype conversions


def test_reshape_matches_numpy_across_spellings() -> None:
    def shapes(
        v: Float64[np.ndarray, "6"], m: Float64[np.ndarray, "2 3"]
    ) -> tuple[float, float, float, float, float, float]:
        col = v.reshape((6, 1))
        pair = v.reshape(2, 3)
        back = m.reshape(6)
        free = np.reshape(m, (3, 2))  # NOT m.T: reshape keeps the row-major flat order, so free[1, 0] is m[0, 2]
        named = np.reshape(v, shape=(3, 2))  # the canonical numpy 2.x keyword spelling
        return (
            float(col[4, 0]),
            float(pair[1, 2]),
            float(back[5]),
            float(free[1, 0]),
            float(np.sum(pair[0])),
            float(named[2, 1]),
        )

    v = np.array([1.0, -2.0, 3.5, 0.25, -4.0, 6.0])
    m = np.array([[0.5, 1.5, -2.5], [3.0, -0.5, 2.0]])
    _assert_python_matches_holoso(shapes, v, m)


def test_reshape_infers_the_one_unknown_dimension_like_numpy() -> None:
    def shapes(
        v: Float64[np.ndarray, "6"], m: Float64[np.ndarray, "2 3"]
    ) -> tuple[float, float, float, float, float, float]:
        flat = m.reshape(-1)
        col = v.reshape(-1, 1)
        row = m.reshape(1, -1)
        pair = v.reshape((-1, 3))
        free = np.reshape(m, shape=(2, -1))
        unbound = np.ndarray.reshape(m, -1)
        return (
            float(flat[4]),
            float(col[5, 0]),
            float(row[0, 3]),
            float(pair[1, 0]),
            float(free[1, 2]),
            float(np.sum(unbound)),
        )

    v = np.array([1.0, -2.0, 3.5, 0.25, -4.0, 6.0])
    m = np.array([[0.5, 1.5, -2.5], [3.0, -0.5, 2.0]])
    _assert_python_matches_holoso(shapes, v, m)


def test_reshape_descriptor_spelling_matches_numpy() -> None:
    def unbound(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "4"]:
        return np.ndarray.reshape(m, 4)

    _assert_python_matches_holoso(unbound, np.array([[1.0, -2.0], [0.5, 3.0]]))


class _BalancedState:
    def __init__(self) -> None:
        self._balance = np.zeros(3)

    def step(self, x: float) -> Float64[np.ndarray, "3 1"]:
        self._balance = self._balance + np.array([x, -x, 2.0 * x])
        return np.array(self._balance.reshape((3, 1)))


def test_reshaped_state_returns_as_an_explicit_copy() -> None:
    # A reshape of persistent state is a live view of its storage, so it returns through the np.array copy.
    sim = _synth(_BalancedState().step).numerical_model.elaborate()
    reference = _BalancedState()
    for x in (1.5, -0.25, 3.0):
        assert np.allclose(_run(sim, x), reference.step(x).flatten(), rtol=1e-9)


def test_dtype_float_builds_a_float_vector_from_bools() -> None:
    def kernel(a: bool, b: bool, c: bool) -> Float64[np.ndarray, "3"]:
        return np.array((a, b, c), dtype=float)

    sim = _sim(kernel)
    for flags in ((True, False, False), (False, True, False), (False, False, True), (False, False, False)):
        got = sim.run(*flags)
        assert all(isinstance(value, holoso.FloatValue) for value in got), flags
        assert [float(value) for value in got] == list(np.array(flags, dtype=float)), flags


def test_dtype_int_truncates_like_numpy() -> None:
    def kernel(x: float) -> tuple[int, int]:
        v = np.asarray(np.array([x, -x]), int)  # the positional dtype spelling
        return v[0], v[1]

    options = _with_operators(default_options(_FMT), frint=lean.frint())
    sim = holoso.synthesize(kernel, options, name="kernel").numerical_model.elaborate()
    for x in (1.9, 0.5, 2.0):
        got = [value for value in sim.run(x) if isinstance(value, holoso.IntValue)]
        assert [int(value) for value in got] == [int(x), int(-x)]


def test_dtype_changing_asarray_mints_a_fresh_array() -> None:
    # A family-changing asarray copies on the host: the source stays mutable and the pair installs into two
    # state slots.
    def fresh(x: int) -> tuple[float, int]:
        src = np.array([x, x + 1])
        out = np.asarray(src, dtype=float)
        src[0] = 7
        return float(out[0]), src[0]

    options = _with_operators(default_options(_FMT), ffromint=lean.ffromint())
    sim = holoso.synthesize(fresh, options, name="kernel").numerical_model.elaborate()
    got = sim.run(3)
    assert isinstance(got[1], holoso.IntValue)
    assert [float(got[0]), int(got[1])] == [3.0, 7]

    class _TwoSlots:
        def __init__(self) -> None:
            self.a = np.zeros(2, dtype=int)
            self.b = np.zeros(2)

        def step(self, x: int) -> float:
            v = np.array([x, x + 1])
            w = np.asarray(v, dtype=float)
            self.a = v
            self.b = w
            return float(w[0])

    sim2 = holoso.synthesize(_TwoSlots().step, options, name="kernel").numerical_model.elaborate()
    # The returned leaf is the public state port that already carries it, so the slots are the whole interface.
    slots = dict(zip((port.name for port in sim2.outputs), sim2.run(4), strict=True))
    assert {name: type(value) for name, value in slots.items()} == {
        "state_a_0": holoso.IntValue,
        "state_a_1": holoso.IntValue,
        "state_b_0": holoso.FloatValue,
        "state_b_1": holoso.FloatValue,
    }
    assert [float(value) for value in slots.values()] == [4.0, 5.0, 4.0, 5.0]


def test_zero_mean_helper_compiles() -> None:
    def zero_mean(x: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        v = np.asarray(x, dtype=float)
        return v - float(np.mean(v))

    _assert_python_matches_holoso(zero_mean, np.array([1.0, 2.0, 4.0]))


# ---------------------------------------------------------------- polyval and the elementwise abs


def test_polyval_matches_numpy_across_argument_kinds() -> None:
    def with_array(p: Float64[np.ndarray, "4"], x: float) -> float:
        return float(np.polyval(p, x))

    _assert_python_matches_holoso(with_array, np.array([2.0, -1.0, 0.5, 3.0]), 1.5)

    def with_tuple(x: float) -> float:
        return float(np.polyval((2.0, -1.0, 3.0), x))

    _assert_python_matches_holoso(with_tuple, 1.5)

    def with_array_x(p: Float64[np.ndarray, "3"], v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return np.polyval(p, v)

    _assert_python_matches_holoso(with_array_x, np.array([1.0, -2.0, 0.5]), np.array([0.5, -3.0]))

    def constant_over_array(v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return np.polyval((2.5,), v)  # the broadcast seed

    _assert_python_matches_holoso(constant_over_array, np.array([1.0, 2.0, 3.0]))

    def empty_over_array(v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return np.polyval((), v)

    _assert_python_matches_holoso(empty_over_array, np.array([1.0, 2.0]))


def test_polyval_preserves_the_integer_family_and_promotes_heterogeneous_coefficients() -> None:
    def int_poly(a: int, b: int, x: int) -> int:
        return np.polyval(np.array([a, b]), x)  # type: ignore[return-value]

    sim = _synth(int_poly).numerical_model.elaborate()
    got = sim.run(3, -7, 5)
    assert isinstance(got[0], holoso.IntValue) and int(got[0]) == 3 * 5 - 7

    def hetero(a: int, x: int) -> float:
        return float(np.polyval((a, 0.5), x))

    # A mixed coefficient tuple converts to float BEFORE the fold, as numpy's asarray does; an integer
    # partial product would rail the 63-bit word here and answer 4x low.
    options = _with_operators(default_options(_FMT), ffromint=lean.ffromint())
    sim2 = holoso.synthesize(hetero, options, name="kernel").numerical_model.elaborate()
    huge = 2**61
    assert float(sim2.run(huge, 4)[0]) == pytest.approx(float(np.polyval((huge, 0.5), 4)), rel=1e-12)


def test_polyval_is_a_horner_chain_of_fused_multiply_adds() -> None:
    def kernel(p: Float64[np.ndarray, "4"], x: float) -> float:
        return float(np.polyval(p, x))

    def over_array(p: Float64[np.ndarray, "3"], v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        return np.polyval(p, v)

    def int_poly(a: int, b: int, c: int, x: int) -> int:
        return np.polyval(np.array([a, b, c]), x)  # type: ignore[return-value]

    # The zero seed folds away entirely, its step being an fma by zero.
    assert _issued(_pinned(kernel, _WITH_FFMA)) == ["r×r+r"] * 3
    assert _issued(_pinned(kernel, default_options(_FMT))) == ["r+r"] * 3 + ["r×r"] * 3
    assert _issued(_pinned(over_array, _WITH_FFMA)) == ["r×r+r"] * 4
    integer = _pinned(int_poly, _WITH_FFMA)
    assert _issued(integer) == ["r+r"] * 2 + ["r×r"] * 2
    assert instance_count(integer.verilog_output.verilog, "imuls") == 1
    assert instance_count(integer.verilog_output.verilog, "iadds") == 1
    _assert_python_matches_holoso(kernel, np.array([2.0, -1.0, 0.5, 3.0]), 1.5, options=_WITH_FFMA)
    _assert_python_matches_holoso(over_array, np.array([1.0, -2.0, 0.5]), np.array([0.5, -3.0]), options=_WITH_FFMA)


def test_abs_on_arrays_across_spellings() -> None:
    def kernel(v: Float64[np.ndarray, "3"], m: Float64[np.ndarray, "2 2"]) -> tuple[float, float, float]:
        return float(np.sum(np.abs(v))), float(np.sum(np.absolute(m))), float(np.sum(abs(v)))

    _assert_python_matches_holoso(kernel, np.array([1.5, -2.0, -0.25]), np.array([[1.0, -3.0], [-4.0, 5.0]]))


def test_abs_on_int_arrays_preserves_the_family() -> None:
    def kernel(a: int, b: int) -> tuple[int, int]:
        v = np.abs(np.array([a, b]))
        return v[0], v[1]

    sim = _synth(kernel).numerical_model.elaborate()
    got = [value for value in sim.run(-3, 7) if isinstance(value, holoso.IntValue)]
    assert [int(value) for value in got] == [3, 7]


def test_abs_answers_a_fresh_array() -> None:
    def kernel(x: float) -> tuple[float, float]:
        src = np.array([x, -x])
        out = np.abs(src)
        src[0] = 1.0
        out[1] = 2.0
        return float(out[0]), src[0] + out[1]

    _assert_python_matches_holoso(kernel, 3.0)


# ---------------------------------------------------------------- joining arrays


def test_concatenate_matches_numpy_across_ranks_and_axes() -> None:
    def vectors(a: Float64[np.ndarray, "2"], b: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "7"]:
        return np.concatenate((a, b, a))

    _assert_python_matches_holoso(vectors, np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0]))

    def rows(m: Float64[np.ndarray, "2 2"], r: Float64[np.ndarray, "1 2"]) -> Float64[np.ndarray, "3 2"]:
        return np.concat([m, r * 2.0])

    _assert_python_matches_holoso(rows, np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0]]))

    def columns(m: Float64[np.ndarray, "2 2"], c: Float64[np.ndarray, "2 1"]) -> Float64[np.ndarray, "2 4"]:
        return np.concatenate([c, m, c], -1)

    _assert_python_matches_holoso(columns, np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0], [6.0]]))


def test_stacking_matches_numpy_across_spellings() -> None:
    v, m, x = np.array([1.5, -2.0]), np.array([[1.0, 2.0], [3.0, 4.0]]), 0.5

    def vstack_rows(v: Float64[np.ndarray, "2"], x: float) -> Float64[np.ndarray, "3 2"]:
        return np.vstack((v, v * x, np.array([[x, 1.0]])))

    def vstack_scalars(x: float) -> Float64[np.ndarray, "2 1"]:
        return np.vstack((x, 2.0))

    def hstack_vectors(v: Float64[np.ndarray, "2"], x: float) -> Float64[np.ndarray, "4"]:
        return np.hstack((x, v, 2.0))

    def hstack_matrices(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 4"]:
        return np.hstack((m, m.T))

    def column_stack_mixed(v: Float64[np.ndarray, "2"], m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 4"]:
        return np.column_stack((v, m, -v))

    def column_stack_scalars(x: float) -> Float64[np.ndarray, "1 2"]:
        return np.column_stack((x, 1.0))

    def stack_scalars(x: float) -> Float64[np.ndarray, "2"]:
        return np.stack((x, 1.0))

    def stack_rows(v: Float64[np.ndarray, "2"], x: float) -> Float64[np.ndarray, "3 2"]:
        return np.stack([v, v + x, v * x])

    def stack_columns(v: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2 2"]:
        return np.stack((v, v + 1.0), -1)

    _assert_python_matches_holoso(vstack_rows, v, x)
    _assert_python_matches_holoso(vstack_scalars, x)
    _assert_python_matches_holoso(hstack_vectors, v, x)
    _assert_python_matches_holoso(hstack_matrices, m)
    _assert_python_matches_holoso(column_stack_mixed, v, m)
    _assert_python_matches_holoso(column_stack_scalars, x)
    _assert_python_matches_holoso(stack_scalars, x)
    _assert_python_matches_holoso(stack_rows, v, x)
    _assert_python_matches_holoso(stack_columns, v)


def test_joining_promotes_mixed_families_and_preserves_the_integer_family() -> None:
    def ints(a: int, b: int) -> Int[np.ndarray, "3"]:
        return np.hstack((a, np.array([b, 4])))

    got = [value for value in _sim(ints).run(1, -2) if isinstance(value, holoso.IntValue)]
    assert [int(value) for value in got] == [1, -2, 4]

    def mixed(v: Float64[np.ndarray, "2"], k: int) -> Float64[np.ndarray, "4"]:
        return np.concatenate((np.array([k]), v, np.array([3])))

    options = _with_operators(default_options(_FMT), ffromint=lean.ffromint())
    sim = holoso.synthesize(mixed, options, name="kernel").numerical_model.elaborate()
    floats = [value for value in sim.run(1.5, 2.5, 5) if isinstance(value, holoso.FloatValue)]
    assert [float(value) for value in floats] == mixed(np.array([1.5, 2.5]), 5).tolist()


def test_joining_answers_a_fresh_array() -> None:
    # The parts are shared by the sequence that carries them, so only the results can be written.
    def kernel(x: float) -> tuple[float, float, float]:
        src = np.array([[x, -x]])
        out = np.vstack((src,))
        cat = np.concatenate((src[0],))
        columns = np.stack((src[0], src[0]), 1)
        out[0, 1] = 2.0
        cat[0] = 4.0
        columns[0, 1] = 5.0
        return src[0, 0] + src[0, 1], out[0, 0] + out[0, 1] + cat[0] + cat[1], columns[0, 0] + columns[0, 1]

    _assert_python_matches_holoso(kernel, 3.0)


def test_joining_many_parts_fits_the_expansion_budget() -> None:
    def kernel(x: float) -> float:
        return float(np.sum(np.hstack([x * float(k) for k in range(500)])))

    _assert_python_matches_holoso(kernel, 0.5)


# ---------------------------------------------------------------- matrix inversion


class VectorMeasurementFilter:
    """
    A 2-state filter with a genuinely 2-D measurement, so the Kalman gain needs the inverse of a runtime 2x2
    innovation covariance: persistent matrix state composed with `np.linalg.inv` across transactions.
    """

    x: Float64[np.ndarray, "2"]
    P: Float64[np.ndarray, "2 2"]

    def __init__(self) -> None:
        self.x = np.zeros(2)
        self.P = np.eye(2) * 10.0

    def update(self, F: Float64[np.ndarray, "2 2"], z: Float64[np.ndarray, "2"]) -> Float64[np.ndarray, "2"]:
        x = F @ self.x
        P = F @ self.P @ F.T + PROC_NOISE
        prediction: Float64[np.ndarray, "2"] = x
        S = OBS @ P @ OBS.T + MEAS_COV
        K = P @ OBS.T @ np.linalg.inv(S)
        self.x = x + K @ (z - OBS @ x)
        self.P = (np.eye(2) - K @ OBS) @ P
        return prediction


def test_a_magnitude_sums_its_squares_by_fused_multiply_adds() -> None:
    def norm3(v: Float64[np.ndarray, "3"]) -> float:
        return float(np.linalg.norm(v))

    def norm4(v: Float64[np.ndarray, "4"]) -> float:
        return float(np.linalg.norm(v))

    # A pair of legs starts from one product and every other square is fused into the sum that takes it; two such
    # sums meet in a plain addition.
    def arithmetic(kernel: Callable[..., object], ops: MirOptions) -> tuple[int, int, int]:
        counts = _mnemonic_counts(kernel, ops)
        return counts.get("fmul", 0), counts.get("ffma", 0), counts.get("fadd", 0)

    assert arithmetic(norm3, mir_options(_WITH_FFMA)) == (1, 2, 0)
    assert arithmetic(norm4, mir_options(_WITH_FFMA)) == (2, 2, 1)
    assert arithmetic(norm3, default_mir(_FMT)) == (3, 0, 2)
    assert arithmetic(norm4, default_mir(_FMT)) == (4, 0, 3)
    _assert_python_matches_holoso(norm3, np.array([1.5, -2.0, 0.25]), options=_WITH_FFMA)
    _assert_python_matches_holoso(norm4, np.array([3.0, -1.25, 0.5, 7.0]), options=_WITH_FFMA)


def test_np_cross_is_kahans_difference_of_products() -> None:
    def cross(u: Float64[np.ndarray, "3"], v: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return np.cross(u, v)

    def int_cross(a: int, b: int, c: int, d: int, e: int, f: int) -> tuple[int, int, int]:
        r = np.cross(np.array([a, b, c]), np.array([d, e, f]))
        return r[0], r[1], r[2]

    # Without the operator the recovered rounding error is nothing, and over integers this is the integer difference.
    fused = _pinned(cross, _WITH_FFMA)
    assert _issued(fused) == ["-r×r+r"] * 3 + ["r+r"] * 3 + ["r×r"] * 3 + ["r×r+-r"] * 3
    assert _issued(_pinned(cross, default_options(_FMT))) == ["r+-r"] * 3 + ["r×r"] * 6
    integer = _pinned(int_cross, _WITH_FFMA)
    assert _issued(integer) == ["r-r"] * 3 + ["r×r"] * 6
    assert instance_count(integer.verilog_output.verilog, "imuls") == 1
    assert instance_count(integer.verilog_output.verilog, "iadds") == 1
    _assert_python_matches_holoso(cross, np.array([1.5, -2.0, 0.25]), np.array([0.5, 4.0, -8.0]), options=_WITH_FFMA)
    sim = integer.numerical_model.elaborate()
    got = [value for value in sim.run(3, -7, 5, 2, 11, -4) if isinstance(value, holoso.IntValue)]
    assert [int(value) for value in got] == np.cross([3, -7, 5], [2, 11, -4]).tolist()

    # What fusing one product alone gets wrong: a vector's product with itself, and a nearly parallel pair.
    fused_sim = fused.numerical_model.elaborate()
    u = np.array([float(_FMT.encode(x)) for x in (1.1, 0.3, 7.7)])
    assert _run(fused_sim, u, u).tolist() == [0.0, 0.0, 0.0]
    nearly_parallel = u * (1.0 + 2.0**-30) + np.array([2.0**-40, 0.0, -(2.0**-41)])
    v = np.array([float(_FMT.encode(float(x))) for x in nearly_parallel])
    exact = [Fraction(u[i]) * Fraction(v[j]) - Fraction(u[j]) * Fraction(v[i]) for i, j in ((1, 2), (2, 0), (0, 1))]
    for got_component, want in zip(_run(fused_sim, u, v).tolist(), exact):
        assert abs(Fraction(got_component) - want) <= 2 * Fraction(unit_roundoff(_FMT)) * abs(want), float(want)


def test_np_linalg_inv_matches_numpy() -> None:
    def inv2(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 2"]:
        return np.linalg.inv(m)

    def inv3(m: Float64[np.ndarray, "3 3"]) -> Float64[np.ndarray, "3 3"]:
        return np.linalg.inv(m)

    # Permutation matrices: a zero leading pivot, so the runtime compare-and-swap network is exercised in the
    # datapath and unpivoted elimination would divide by zero.
    _assert_python_matches_holoso(inv2, np.array([[0.0, 1.0], [1.0, 0.0]]))
    _assert_python_matches_holoso(inv3, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    _assert_python_matches_holoso(inv3, np.eye(3))
    rng = np.random.default_rng(0x1481)
    for n, kernel in ((2, inv2), (3, inv3)):
        _assert_python_matches_holoso(kernel, rng.uniform(-1.0, 1.0, (n, n)) + np.eye(n) * n)
        factor = np.tril(rng.uniform(-1.0, 1.0, (n, n)), -1) + np.diag(rng.uniform(1.0, 2.0, n))
        _assert_python_matches_holoso(kernel, factor @ factor.T)  # SPD


def test_np_linalg_inv_eliminates_by_fused_multiply_adds() -> None:
    def inv2(m: Float64[np.ndarray, "2 2"]) -> Float64[np.ndarray, "2 2"]:
        return np.linalg.inv(m)

    # Each elimination step is `row - factor*pivot_row`, one firing with the fused operator and two without. The pivot
    # swap is one comparison and six selects either way.
    fused, apart = _pinned(inv2, _WITH_FFMA), _pinned(inv2, default_options(_FMT))
    assert _issued(fused) == ["-r×r+r"] * 5 + ["r/r"] * 5 + ["|r|>|r|"]
    assert _issued(apart) == ["r+-r"] * 5 + ["r/r"] * 5 + ["r×r"] * 5 + ["|r|>|r|"]
    for result in (fused, apart):
        assert sum("?" in landing for landing in landings(result.verilog_output.verilog)) == 6
    _assert_python_matches_holoso(inv2, np.array([[0.0, 1.0], [1.0, 0.0]]), options=_WITH_FFMA)
    _assert_python_matches_holoso(inv2, np.array([[4.0, 1.0], [-2.0, 3.0]]), options=_WITH_FFMA)


def test_np_linalg_inv_1x1_is_the_reciprocal() -> None:
    def inv1(m: Float64[np.ndarray, "1 1"]) -> Float64[np.ndarray, "1 1"]:
        return np.linalg.inv(m)

    assert _run(_sim(inv1), np.array([[4.0]]))[0] == 0.25


def test_np_linalg_inv_solve_composition() -> None:
    def solve(a: Float64[np.ndarray, "3 3"], b: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
        return np.linalg.inv(a) @ b  # type: ignore[no-any-return]

    a = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 5.0]])
    _assert_python_matches_holoso(solve, a, np.array([1.0, -2.0, 0.5]))


def test_stateful_filter_with_matrix_inversion_matches_numpy_across_transactions() -> None:
    sim = holoso.synthesize(
        VectorMeasurementFilter().update, default_options(_FMT), name="vector_tracker"
    ).numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == [
        "out_0", "out_1", "state_P_0_0", "state_P_0_1", "state_P_1_0", "state_P_1_1", "state_x_0", "state_x_1",
    ]  # fmt: skip
    reference = VectorMeasurementFilter()
    rng = np.random.default_rng(0x2D2D)
    F = np.array([[1.0, 0.1], [0.0, 1.0]])
    for step in range(6):
        z = np.array([float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))])
        got = _run(sim, F, z)
        prediction = reference.update(F, z)
        want = np.array([float(v) for v in (*prediction, *reference.P.flatten(), *reference.x)])
        assert np.all(np.isfinite(want))
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12), step


def test_matrix_state_transposed_under_a_shape_guard_across_transactions() -> None:
    # The reset snapshot fixes the shape, so the guard folds identically in the scan and in lowering, while the
    # attribute itself is reassigned every transaction. Compare every port by NAME: the returned leaf is deduped onto
    # the public state port that already carries it, so a positional comparison would read the wrong wire.
    class Flip:
        def __init__(self) -> None:
            self.P = np.array([[1.0, 2.0], [3.0, 4.0]])
            self.s = 0.0

        def step(self, x: float) -> float:
            self.P = np.array(
                self.P.T
            )  # an explicit copy: the bare view shares the storage of the slot it installs into
            if self.P.ndim == 2:
                self.s = self.s + self.P[0][1] * x
            return self.s

    sim = _sim(Flip().step)
    ports = [p.name for p in sim.outputs]
    assert ports == ["state_P_0_0", "state_P_0_1", "state_P_1_0", "state_P_1_1", "state_s"]
    reference = Flip()
    for _ in range(4):
        want = reference.step(2.0)
        got = dict(zip(ports, [float(v) for v in sim.run(2.0)]))
        assert got["state_s"] == pytest.approx(want)
        assert [got[f"state_P_{i}_{j}"] for i in range(2) for j in range(2)] == pytest.approx(
            list(reference.P.flatten())
        )


def test_matrix_product_inside_a_comprehension_inside_a_loop() -> None:
    # The stub is inlined from inside a comprehension element, itself inside an unrolled loop, and its result feeds
    # persistent state. Exercises the interaction of aggregate iteration, comprehension scoping, and stub inlining.
    class Accumulate:
        def __init__(self) -> None:
            self.acc = 0.0

        def step(self, a: Float64[np.ndarray, "2 2"], v: Float64[np.ndarray, "2"]) -> float:
            for _ in range(2):
                w = [(a @ v)[k] + (a.T @ v)[k] for k in range(2)]
                self.acc = self.acc + w[0] + w[1]
            return self.acc

    a, v = np.array([[1.0, 0.5], [-0.5, 2.0]]), np.array([3.0, -1.0])
    sim = _sim(Accumulate().step)
    reference = Accumulate()
    for _ in range(3):
        want = reference.step(a, v)
        assert _run(sim, a, v)[0] == pytest.approx(want)


def test_for_over_an_aggregate_inside_a_while_loop() -> None:
    # A target first bound inside the loop is not loop-carried, so aggregate iteration composes with a back-edge loop.
    class SumRows:
        def __init__(self) -> None:
            self.s = 0.0

        def step(self, m: Float64[np.ndarray, "2 2"], n: float) -> float:
            j = 0.0
            while j < n:
                for row in m:
                    self.s = self.s + row[0]
                j = j + 1.0
            return self.s

    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    sim = _sim(SumRows().step)
    reference = SumRows()
    for _ in range(3):
        want = reference.step(m, 2.0)
        assert _run(sim, m, 2.0)[0] == pytest.approx(want)
