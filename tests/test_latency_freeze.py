"""
Golden schedule-length freeze over the WHOLE example matrix -- a committed regression guard on scheduling
efficiency, standing in for the deferred makespan optimization work. Every spec is frozen at every format it
declares, and every case of the matrix looks its row up, so a newly added example cannot escape the guard by
omission.

The differential fuzzer and the example-reference suite compare output VALUES only; they are structurally blind
to cycle count, so a schedule that still computes the right result but takes longer -- a wasted cycle, a lost
cross-block overlap, an over-pipelining congestion regression -- passes them silently. This test pins each
kernel's (min latency, last microcode PC). The min latency is the cost of the shortest path, the public
`SynthesisResult.latency[0]`; the last PC is the last address of the emitted microcode ROM -- the end of the static
schedule across every block (a zero-based PC, not a word count) -- so the full schedule is pinned even for a
data-dependent branch/loop kernel whose public max latency is reported as None (its loop body would otherwise be
unguarded). Both are fixed by the scheduler before register-allocation annealing, so they are independent of
`HOLOSO_REGALLOC_EFFORT`. A deliberate schedule change is expected to update the frozen value in the same commit.

A few configurations outside the matrix -- the ones the fabric gate in `test_metrics` builds besides the matrix's own --
are frozen the same way.

It also folds in the chained-copy kernel shape -- a state assignment `self.a = self.b` where both sides are slots, so
one slot's live-out reads another slot's live-in (the register allocator's `tapped_by_other` path). Two purpose-built
kernels (a float delay line and a boolean shift register) pin it in both banks, and a behavioral check confirms the
chained copy still captures each old value before it is overwritten, and that `reset` reloads every tap -- which the
value-blind schedule freeze cannot.

A slot installed at the accepted-output edge from a Ret block that computes nothing is pinned relationally where it can
be: such a kernel takes exactly as long as its stateless twin returning the live-out instead.
"""

import dataclasses
from collections.abc import Callable

import pytest

import holoso
from holoso import FloatFormat, Options
from holoso._eel import lower as lower_frontend
from holoso._lir import Boundary
from holoso._lir._ir import InPlace
from holoso._mir import lower as lower_to_mir

from ._examples import ExampleSpec, ImuFusion, SPECS, ekf1_stateful, ekf1_stateless
from ._modelref import (
    build_lir,
    mir_options,
    default_mir,
    default_options,
    DEFAULT_UNROLL_MAX_TRIPS,
    EMPTY_RET_KERNELS,
    loop_exit_output,
    merge_bool_output,
    merge_wide_output,
    OptionsCase,
    PIPELINE_OPTIONS_CASES,
)
from ._public import last_address
from . import _options as lean

# Kernel label -> frozen (min latency, last microcode PC). A spec listing two formats is frozen at both,
# since the second exists precisely to exercise a different pipeline depth.
_FROZEN_SCHEDULE: dict[str, tuple[int, int]] = {
    "madd-e8m36": (9, 9),
    "signal_window-e8m36": (9, 9),
    "poly3-e8m36": (14, 14),
    "iir1_lpf-e8m36": (9, 9),
    "iir1_hpf-e8m36": (11, 11),
    "pid-e8m36": (25, 44),
    "schmitt_trigger-e8m36": (6, 6),
    "quadrature_encoder-e8m36": (6, 6),
    "phase_frequency_detector-e8m36": (6, 6),
    "latching_fault_register-e8m36": (5, 5),
    "majority_voter-e6m18": (10, 15),
    # The turn-native trigonometric ABI lets the phase scaling meet the cores' own conversion and cancel, so the I/Q
    # oscillator's two general multiplies collapse to one exponent add.
    "iq_oscillator-e8m36": (37, 37),
    "nco-e6m18": (8, 8),
    # The sixteen pixel lanes scale, clamp and round independently on the float operators while the
    # integer statistics reduce pairwise alongside, and the row and frame ends are real branches -- so the
    # shortest static path is a mid-row beat, and the last PC covers the frame end with its log2, three exp2 and
    # the actuator split. The row and frame tests fold into one, which a mid-row beat computes too.
    "image_agc_streamed-e8m36": (31, 96),
    "pwm-e6m18": (8, 8),
    "debouncer-e6m18": (6, 6),
    "priority_encoder-e6m18": (19, 19),
    "crc32-e6m18": (29, 29),
    "fixed_point_pi-e6m18": (19, 19),
    "lfsr16-e6m18": (8, 8),
    "tunable_lowpass-e6m18": (6, 6),
    # Branchy kernels whose phi-arm installs have settled sources (boolean/float live-out constants, or an
    # input/state read) on the normal path -- no read-first push, so each lands within the work boundary,
    # shrinking every downstream block base.
    "uart_tx-e6m18": (9, 29),
    "uart_rx-e6m18": (5, 40),
    # The loop body's tail copy (y <- y_next) sources y_next, which is NOT the block's last work (delta = y_next - y
    # is), so the install fits at the work makespan instead of one past it -- shaving a cycle off every iteration.
    # The convergence test is statically true on entry (delta is seeded above the tolerance), so the first trip is
    # peeled at compile time and only trips 2..N remain residual: one body's worth of extra microcode, and a realized
    # transaction that is shorter, not longer (test_cycle_model).
    "recip_newton-e8m36": (19, 30),
    # The all-false early return and the break-terminated candidate scan survive as real branches, so the
    # frozen last PC covers the full active path with every scan trip taken. Its constant arms, like the copy-only
    # arms of remainder and octave_index, are threaded into the blocks that branch to them.
    "finite_set_current_controller-e8m36": (99, 125),
    "remainder-e8m36": (28, 39),
    "octave_index-e6m18": (9, 23),
    "octave_index-e8m36": (9, 29),
    "equal_temperament-e8m36": (15, 15),
    "cordic_sincos-e8m36": (80, 80),
    "polar_to-e8m36": (40, 40),
    "polar_from-e8m36": (27, 27),
    # The three pivot-swap diamonds of the 3x3 Gauss-Jordan inversion if-convert into selects, so the whole
    # kernel is one straight-line block serialized on the pooled divider.
    "rigid_body_scalar-e8m36": (81, 81),
    "kepler-e8m36": (47, 92),
    "integrator-e8m36": (10, 10),
    "ekf1_stateless-e8m36": (125, 125),
    # The two graduated filter examples: both are straight-line (the FIR's static tap loop unrolls, the biquad has no
    # control flow at all), so their whole schedule is one block and min latency equals last PC.
    "fir-e8m36": (11, 11),
    "biquad-e8m36": (12, 12),
    # No sum is computed as a multiple of another, so the two covariance sums run side by side rather than in series.
    "ekf1_stateful-e8m36": (123, 123),
    # The clamped flux update is a short fadd/fmul/fcmp dataflow serialized behind the long CORDIC atan2 tail, and
    # the aligning first transaction is a real branch around the whole integrator -- so the shortest static path is
    # the one that adopts the prior, well under the last PC that covers the integrating arm.
    "flux_observer-e8m36": (51, 65),
    # The controller that embeds that observer: the same atan2 tail, then a sincos, a norm, and the divides of the
    # limiter and the modulator, with the alignment, the branch-cut correction and the anti-windup freeze all
    # surviving as real branches -- so the last PC covers arms the shortest static path does not.
    "foc-e8m36": (188, 220),
    # The fusion capstone: three rsqrt sites, each a root and a division on one divider (a native rsqrt operator would
    # fold the division away too), the gate and first-sample diamonds as real branches, and the clamp on the comparator.
    "imu_fusion-e8m36": (188, 313),
    "imu_fusion-e6m18": (170, 271),
}


def _label(spec: ExampleSpec, fmt: FloatFormat) -> str:
    return f"{spec.name}-e{fmt.wexp}m{fmt.wman}"


_CASES = [(spec, fmt) for spec in SPECS for fmt in spec.formats]


@pytest.mark.parametrize("spec,fmt", [pytest.param(s, f, id=_label(s, f)) for s, f in _CASES])
def test_schedule_length_is_frozen(spec: ExampleSpec, fmt: FloatFormat) -> None:
    # Each spec is driven at its OWN configuration, since an integer-heavy kernel needs a word the shared default does
    # not supply.
    label = _label(spec, fmt)
    result = holoso.synthesize(spec.make_kernel(), spec.options(fmt), name=spec.name)
    got = (result.latency[0], last_address(result.verilog_output.verilog))
    assert got == _FROZEN_SCHEDULE[label], (
        f"{label}: scheduling efficiency changed -- (min latency, last PC) {got} differs from the frozen "
        f"{_FROZEN_SCHEDULE[label]}. If this is a deliberate schedule improvement, update the frozen value."
    )


class _Delay3:
    def __init__(self) -> None:
        self.x0 = 0.0
        self.x1 = 0.0
        self.x2 = 0.0

    def __call__(self, x: float) -> float:
        out = self.x2
        self.x2 = self.x1
        self.x1 = self.x0
        self.x0 = x
        return out


class _BoolShift3:
    def __init__(self) -> None:
        self.b0 = False
        self.b1 = False
        self.b2 = False

    def __call__(self, b: bool) -> bool:
        out = self.b2
        self.b2 = self.b1
        self.b1 = self.b0
        self.b0 = b
        return out


# Chained-copy kernels and their frozen (min latency, last PC). _Delay3 exercises the wide bank's tapped_by_other path,
# _BoolShift3 the boolean bank's. _FMT is the wide e8m36 datapath the example matrix uses.
_FMT = FloatFormat(8, 36)
_CHAINED_COPY: list[tuple[str, type[_Delay3] | type[_BoolShift3], tuple[int, int]]] = [
    ("delay3", _Delay3, (1, 1)),
    ("bool_shift3", _BoolShift3, (1, 1)),
]


@pytest.mark.parametrize("name,kernel_cls,frozen", _CHAINED_COPY)
def test_chained_copy_schedule_is_frozen(
    name: str, kernel_cls: type[_Delay3] | type[_BoolShift3], frozen: tuple[int, int]
) -> None:
    # The premise stays on the LIR: no reader of the emitted Verilog names how a slot installs.
    lir = build_lir(
        lower_to_mir(lower_frontend(kernel_cls().__call__, DEFAULT_UNROLL_MAX_TRIPS).hir, default_mir(_FMT)), name
    )
    assert all(
        not isinstance(slot.install, InPlace) for slot in lir.state_slots
    ), f"{name}: a chained-copy slot unexpectedly coalesced; the tapped_by_other path is no longer exercised"
    result = holoso.synthesize(kernel_cls().__call__, default_options(_FMT), name=name)
    got = (result.latency[0], last_address(result.verilog_output.verilog))
    assert got == frozen, (
        f"{name}: scheduling efficiency changed -- (min latency, last PC) {got} differs from the frozen {frozen}. "
        f"If this is a deliberate schedule improvement, update the frozen value."
    )


class _Delay1:
    def __init__(self) -> None:
        self.x = 0.0

    def __call__(self, x: float) -> float:
        out = self.x
        self.x = x
        return out


def _passthrough(x: float) -> float:
    return x


@pytest.mark.parametrize(
    "stateful,stateless",
    [
        pytest.param(lambda: _Delay1().__call__, _passthrough, id="delay"),
        pytest.param(EMPTY_RET_KERNELS["merge_wide"], merge_wide_output, id="merge_wide"),
        pytest.param(EMPTY_RET_KERNELS["merge_bool"], merge_bool_output, id="merge_bool"),
        pytest.param(EMPTY_RET_KERNELS["loop_exit"], loop_exit_output, id="loop_exit"),
    ],
)
@pytest.mark.parametrize("config", PIPELINE_OPTIONS_CASES, ids=lambda config: config.label)
def test_a_boundary_install_costs_what_an_output_does(
    config: OptionsCase, stateful: Callable[[], Callable[..., object]], stateless: Callable[..., object]
) -> None:
    # The install samples its source on the exit PC, as an output does.
    options = config.make_options(_FMT)
    mir = lower_to_mir(lower_frontend(stateful(), DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options))
    lir = build_lir(mir, "k")
    assert not next(block for block in mir.blocks if block.id == mir.ret_block).operations and all(
        isinstance(slot.install, Boundary) for slot in lir.state_slots
    )
    installed = holoso.synthesize(stateful(), options, name="installed").latency
    assert installed == holoso.synthesize(stateless, options, name="returned").latency


@pytest.mark.parametrize(
    "label,frozen",
    [
        ("spill_into_ret", {"default": (6, False), "staged": (8, True), "combinational": (5, False)}),
        ("spill_into_ret_bool", {"default": (8, True), "staged": (11, True), "combinational": (6, True)}),
    ],
)
@pytest.mark.parametrize("config", PIPELINE_OPTIONS_CASES, ids=lambda config: config.label)
def test_a_spill_into_an_empty_ret_schedule_is_frozen(
    config: OptionsCase, label: str, frozen: dict[str, tuple[int, bool]]
) -> None:
    # A live-out computed in the loop header that lands in the Ret block keeps the Ret's PC and has no stateless twin
    # to compare against; the second column pins where it does.
    options = config.make_options(_FMT)
    min_latency, ret_takes_pc = frozen[config.label]
    assert holoso.synthesize(EMPTY_RET_KERNELS[label](), options, name="spill").latency[0] == min_latency
    mir = lower_to_mir(lower_frontend(EMPTY_RET_KERNELS[label](), DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options))
    assert (mir.ret_block in build_lir(mir, "spill").block_base) == ret_takes_pc


def test_chained_copy_captures_old_values() -> None:
    """
    The chained copy must sample each slot's OLD value before the bundle overwrites it, so a 3-tap line delays its
    input by exactly three transactions, and `reset` reloads every tap, so the line restarts emitting the initial
    values. A value-blind schedule freeze cannot see a read-after-write miscompile here.
    """
    fmt = _FMT
    fmodel = holoso.synthesize(_Delay3().__call__, default_options(fmt), name="delay3").numerical_model.elaborate()
    fref = _Delay3()
    for x in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        assert float(fmodel.run(x)[0]) == fref(x)
    fmodel.reset()
    fref = _Delay3()
    for x in (9.0, 10.0, 11.0, 12.0):
        assert float(fmodel.run(x)[0]) == fref(x), f"post-reset mismatch at x={x}"

    bmodel = holoso.synthesize(
        _BoolShift3().__call__, default_options(fmt), name="bool_shift3"
    ).numerical_model.elaborate()
    bref = _BoolShift3()
    for b in (True, False, True, True, False, True, True, True):  # every tap holds True when the reset comes
        assert bool(bmodel.run(b)[0]) == bref(b)
    bmodel.reset()
    bref = _BoolShift3()
    for b in (True, True, False, True):
        assert bool(bmodel.run(b)[0]) == bref(b), f"post-reset mismatch at b={b}"


# Configurations outside the matrix, each frozen as (min latency, last PC): the matrix builds the majority voter at the
# narrow format only, never gives the EKF a second multiplier, and builds the stateful EKF from a nondefault reset and
# the IMU fusion filter from nondefault limits.
_FROZEN_VARIANTS: dict[str, tuple[Callable[[], Callable[..., object]], Options, tuple[int, int]]] = {
    "majority_voter_e8m36": (
        next(s for s in SPECS if s.name == "majority_voter").make_kernel,
        default_options(_FMT),
        (10, 15),
    ),
    "ekf1_stateless_fmul2": (
        lambda: ekf1_stateless.update_x_P,
        dataclasses.replace(
            default_options(_FMT),
            operator=dataclasses.replace(default_options(_FMT).operator, fmul=lean.fmul(instances=2)),
        ),
        (78, 78),
    ),
    "ekf1_stateful_default_reset": (lambda: ekf1_stateful.Ekf1().update, default_options(_FMT), (125, 125)),
    "imu_fusion_default_limits": (lambda: ImuFusion().update, default_options(_FMT), (188, 313)),
}


@pytest.mark.parametrize("name", list(_FROZEN_VARIANTS))
def test_a_configuration_outside_the_matrix_keeps_its_schedule_length(name: str) -> None:
    make_kernel, options, frozen = _FROZEN_VARIANTS[name]
    result = holoso.synthesize(make_kernel(), options, name=name)
    got = (result.latency[0], last_address(result.verilog_output.verilog))
    assert got == frozen, (
        f"{name}: scheduling efficiency changed -- (min latency, last PC) {got} differs from the frozen {frozen}. "
        f"If this is a deliberate schedule improvement, update the frozen value."
    )
