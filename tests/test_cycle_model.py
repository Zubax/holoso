"""
Tests for the cycle-accurate NumericalSimulator: the per-clock `tick` interface, the data-dependent latency
a caller recovers by counting ticks, and bounded-memory execution of an arbitrarily deep loop.

The bit-exactness of the outputs themselves is covered by the broad model-equivalence suites (which call the model
transaction-level via `run`) and, against the RTL, by the cycle-accurate cosim lockstep. Here we exercise the
cycle-level behavior: that `tick` reaches `out_valid` on the cycle the RTL would, that the count is data-dependent
on a branchy/looping kernel, and that a hard loop does not blow up state.
"""

import random
import sys
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest

import holoso
from holoso import BoolType, FloatFormat, IntValue, NumericalSimulator, SynthesisResult
from holoso._value import ScalarLike, ScalarValue

from ._modelref import EMPTY_RET_VECTORS, EXIT_ARM_KERNELS, EXIT_ARM_VECTORS, LoopExitSlot, default_options

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import madd  # noqa: E402
import poly3  # noqa: E402
from cordic_sincos import CordicSinCos  # noqa: E402
from ekf1_stateless import update_x_P  # noqa: E402
from iir1_lpf import IIR1LPF  # noqa: E402
from majority_voter import MajorityVoter  # noqa: E402
from octave_index import octave_index  # noqa: E402
from phase_frequency_detector import PhaseFrequencyDetector  # noqa: E402
from quadrature_encoder import QuadratureEncoder  # noqa: E402
from recip_newton import NewtonReciprocal  # noqa: E402
from remainder import remainder  # noqa: E402
from schmitt_trigger import SchmittTrigger  # noqa: E402

_FMT = FloatFormat(8, 36)


def _synthesize(factory: Callable[[], Callable[..., object]], name: str) -> SynthesisResult:
    return holoso.synthesize(factory(), default_options(_FMT), name=name)


def _random_inputs(model: NumericalSimulator, rng: random.Random) -> list[ScalarLike]:
    return [
        bool(rng.randint(0, 1)) if isinstance(port.scalar_type, BoolType) else rng.uniform(-3.0, 3.0)
        for port in model.inputs
    ]


def _drive(model: NumericalSimulator, inputs: list[ScalarLike]) -> tuple[list[ScalarValue], int]:
    model.set_inputs(*inputs)
    while not model.in_ready:
        model.tick(in_valid=False, out_ready=True)
    model.tick(in_valid=True, out_ready=False)  # accept: pc 0 -> 1
    latency = 1
    while not model.out_valid:
        model.tick(in_valid=False, out_ready=False)
        latency += 1
    outputs = model.output_values
    model.tick(in_valid=False, out_ready=True)  # accept the output, advancing the persistent state
    return outputs, latency


@pytest.mark.parametrize("name,factory", [("madd", lambda: madd.madd), ("poly3", lambda: poly3.poly3)])
def test_tick_and_call_agree(name: str, factory: Callable[[], Callable[..., object]]) -> None:
    # The hand-driven tick loop and the run() convenience must produce the same outputs: run() is just a tick
    # driver, and the cycle count it would observe is the loop count below.
    result = _synthesize(factory, name)
    by_tick = result.numerical_model.elaborate()
    by_call = result.numerical_model.elaborate()
    rng = random.Random(1)
    for _ in range(8):
        inputs = _random_inputs(by_tick, rng)
        ticked_out, _cycles = _drive(by_tick, inputs)
        called_out = by_call.run(*inputs)
        assert [v.bits for v in ticked_out] == [v.bits for v in called_out]  # type: ignore[union-attr]


@pytest.mark.parametrize("name", ["madd", "poly3", "cordic_sincos", "ekf1_stateless"])
def test_single_path_latency_is_the_static_latency(name: str) -> None:
    # A kernel with one forward path realizes exactly its static latency -- the cycle count a caller recovers by
    # counting ticks.
    factories: dict[str, Callable[[], Callable[..., object]]] = {
        "madd": lambda: madd.madd,
        "poly3": lambda: poly3.poly3,
        "cordic_sincos": lambda: CordicSinCos().__call__,
        "ekf1_stateless": lambda: update_x_P,
    }
    result = _synthesize(factories[name], name)
    latency_min, latency_max = result.latency
    assert latency_max == latency_min, "a single forward path has an exact public latency"
    model = result.numerical_model.elaborate()
    rng = random.Random(7)
    for _ in range(8):
        _outputs, cycles = _drive(model, _random_inputs(model, rng))
        assert cycles == latency_min


def _accept_periods(model: NumericalSimulator, vectors: list[list[ScalarLike]]) -> list[int]:
    # With in_valid and out_ready held high, each transaction is accepted on the first cycle the kernel can take it and
    # its result is taken on the cycle it is presented, so the gap between consecutive accepts is one transaction's
    # accept-to-accept period. The trailing repeat of the first vector closes the last period.
    accepts: list[int] = []
    cycle = 0
    for vector in [*vectors, vectors[0]]:
        model.set_inputs(*vector)
        while not model.in_ready:
            model.tick(in_valid=True, out_ready=True)
            cycle += 1
        accepts.append(cycle)
        model.tick(in_valid=True, out_ready=True)
        cycle += 1
    return [later - earlier for earlier, later in zip(accepts, accepts[1:])]


@pytest.mark.parametrize("name", ["madd", "poly3", "iir1_lpf"])
def test_back_to_back_transactions_start_every_initiation_interval(name: str) -> None:
    factories: dict[str, Callable[[], Callable[..., object]]] = {
        "madd": lambda: madd.madd,
        "poly3": lambda: poly3.poly3,
        "iir1_lpf": lambda: IIR1LPF().__call__,
    }
    result = _synthesize(factories[name], name)
    ii_min, ii_max = result.initiation_interval
    assert ii_max == ii_min, "a single forward path has an exact public initiation interval"
    model = result.numerical_model.elaborate()
    rng = random.Random(11)
    assert _accept_periods(model, [_random_inputs(model, rng) for _ in range(6)]) == [ii_min] * 6


@pytest.mark.parametrize("label", list(EXIT_ARM_KERNELS))
def test_the_shortest_back_to_back_period_is_the_static_initiation_interval(label: str) -> None:
    result = _synthesize(lambda: EXIT_ARM_KERNELS[label], label)
    periods = _accept_periods(result.numerical_model.elaborate(), [list(vector) for vector in EXIT_ARM_VECTORS])
    assert min(periods) == result.initiation_interval[0] and len(set(periods)) > 1


def test_the_loop_latency_of_each_trip_count_is_frozen() -> None:
    # Newton's reciprocal iterates until its update falls below the tolerance, so each input takes its own number of
    # loop trips and its own transaction latency -- the data-dependent latency a single static figure cannot express.
    # The realized latency is frozen per input; it is not monotone in the input because the trip count is not.
    result = _synthesize(lambda: NewtonReciprocal().__call__, "recip")
    model = result.numerical_model.elaborate()
    latencies = [_drive(model, [x])[1] for x in (0.5, 0.9, 1.3, 1.7, 2.5, 3.5, 6.0, 12.0)]
    assert latencies == [83, 51, 51, 51, 67, 147, 115, 99]
    assert min(latencies) > result.latency[0], "every realized latency exceeds the not-taken lower bound"


def test_inputs_latch_at_the_accept_edge() -> None:
    # The RTL parallel-loads the input registers only on the accept edge (in_ready && in_valid), so the presented
    # values may change while a transaction is in flight without disturbing it; the model must do the same. The
    # kernel reads `x` again after the add commits, so a mid-flight change would corrupt that late read.
    def read_late(x: int) -> int:
        return (x + 7) * x

    model = holoso.synthesize(read_late, default_options(_FMT), name="read_late").numerical_model.elaborate()
    model.set_inputs(1)
    model.tick(in_valid=True, out_ready=False)  # accept x=1
    assert not model.in_ready
    model.set_inputs(3)  # the bus changes mid-flight; the accepted transaction must keep x=1
    while not model.out_valid:
        model.tick(in_valid=False, out_ready=False)
    first = model.output_values[0]
    assert isinstance(first, IntValue) and int(first) == (1 + 7) * 1
    model.tick(in_valid=False, out_ready=True)  # take the output; the machine is idle again
    # The presented values persist like an idle input bus, so the next accept latches x=3.
    model.tick(in_valid=True, out_ready=False)
    while not model.out_valid:
        model.tick(in_valid=False, out_ready=False)
    second = model.output_values[0]
    assert isinstance(second, IntValue) and int(second) == (3 + 7) * 3


def _count_down_transaction(model: NumericalSimulator, trips: int) -> None:
    model.set_inputs(float(trips))
    model.tick(in_valid=True, out_ready=False)
    cycles = 1
    while not model.out_valid:
        model.tick(in_valid=False, out_ready=False)
        cycles += 1
    assert cycles == 6 + 10 * trips
    assert model.output_values == [_FMT.encode(0.0)]
    model.tick(in_valid=False, out_ready=True)


def test_deep_loop_runs_in_bounded_memory() -> None:
    # The per-clock model holds only the register files and a small in-flight buffer, so a loop with a very high trip
    # count executes without unbounded growth. `count_down` runs `n` iterations; at n=20000 that is hundreds of
    # thousands of ticks completing in bounded memory and time -- a global-timeline design would be O(trips^2).
    # The short transactions first build whatever the model allocates once; past them, a model retaining even one
    # machine word per tick would hold over a megabyte by the end of the deep one, against a few kilobytes in flight.
    model = _synthesize(lambda: _count_down, "count_down").numerical_model.elaborate()
    for trips in (0, 10):
        _count_down_transaction(model, trips)
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        _count_down_transaction(model, 20000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak - before < 64 * 1024, f"{peak - before} bytes allocated at the peak of the deep transaction"


def _count_down(n: float) -> float:
    # A runtime-trip-count loop: subtract 1.0 until the value is no longer positive. The trip count is the input, so
    # it can be made arbitrarily large to stress the model's bounded state.
    while n > 0.0:
        n = n - 1.0
    return n


# The realized worst-case in_valid->out_valid latency over a FIXED adversarial input sequence per kernel, frozen.
# This is the regression guard for the project's true goal -- realized per-transaction latency in multi-
# block kernels -- which the static last_pc gate alone cannot express: a per-iteration drain regression is amplified by
# the loop trip count (recip_newton, remainder), and a branchy kernel's worst arm may not be its longest static path.
# Each tuple is (factory, input vectors, frozen worst-case latency). The vectors are chosen to hit the draining/long
# paths (schmitt's deadband, quadrature's simultaneous-change fault, pfd's both-pending, the loops' high-trip inputs).
# The bound is `<=` so a future optimization may lower it; a regression that re-inflates a per-block drain trips it.
# If-conversion collapsed schmitt, pfd, and iir1_lpf to a single block (a fixed-latency transaction, down from tens of
# cycles of branch-block drain); quadrature/recip/remainder stay multi-block and data-dependent. iir1_lpf is the
# canonical "if-conversion RAISES the static min latency but LOWERS the realized one" case (its rare cheap first-sample
# path is unified away, yet every realized transaction is the steady-state one, which only this guard pins -- the
# static metrics gate sees only the raised static min latency).
_T, _F = True, False
_WORST_CASE_LATENCY: dict[str, tuple[Callable[[], Callable[..., object]], list[list[ScalarLike]], int]] = {
    "schmitt_trigger": (lambda: SchmittTrigger().__call__, [[2.0], [-2.0], [0.0], [0.5], [-0.5], [3.0]], 6),
    "iir1_lpf": (lambda: IIR1LPF().__call__, [[1.0], [-2.0], [0.5], [3.0], [-1.5], [0.0]], 9),
    "quadrature_encoder": (
        lambda: QuadratureEncoder().__call__,
        [[_T, _F], [_T, _T], [_F, _F], [_F, _T], [_T, _T], [_F, _F]],
        6,
    ),
    "phase_frequency_detector": (
        lambda: PhaseFrequencyDetector().__call__,
        [[_T, _F, _F], [_F, _T, _F], [_T, _T, _F], [_F, _F, _T], [_T, _F, _F], [_F, _F, _T]],
        6,
    ),
    "majority_voter": (
        lambda: MajorityVoter().__call__,
        [[_T, _T, _T, _F, _F, _F], [_T, _T, _T, _T, _T, _T], [_T, _F, _T, _F, _T, _F], [_F, _T, _T, _T, _T, _T]],
        14,
    ),
    "recip_newton": (lambda: NewtonReciprocal().__call__, [[0.5], [1.0], [2.0], [1.7], [2.9], [0.35]], 115),
    "remainder": (
        lambda: remainder,
        [[1.0, 1.0], [7.0, 3.0], [1000.0, 1.0], [123.0, 4.0], [50.0, 7.0], [2.5, 2.5]],
        235,
    ),
    "octave_index": (lambda: octave_index, [[8.0], [0.1], [1.0], [32.0], [0.03], [-3.0]], 84),
}


@pytest.mark.parametrize("name", list(_WORST_CASE_LATENCY))
def test_realized_latency_stays_between_the_static_lower_bound_and_the_frozen_worst_case(name: str) -> None:
    # The realized per-transaction latency over a fixed adversarial input set must not exceed its frozen worst case.
    # This is the teeth behind the latency-reduction work: a per-block drain regression re-inflates the count,
    # amplified across loop trips. Nor may any transaction finish sooner than the static lower bound promises.
    factory, vectors, worst = _WORST_CASE_LATENCY[name]
    result = _synthesize(factory, name)
    model = result.numerical_model.elaborate()
    realized = [_drive(model, inputs)[1] for inputs in vectors]
    assert (
        max(realized) <= worst
    ), f"{name}: realized worst-case latency regressed {worst} -> {max(realized)} ({realized})"
    assert min(realized) >= result.latency[0], f"{name}: {realized} undercuts the static lower bound"


@pytest.mark.parametrize("label", list(EXIT_ARM_KERNELS))
def test_the_shortest_realized_latency_is_the_static_lower_bound(label: str) -> None:
    # The static min latency is a lower bound over CFG paths; on these kernels the shortest CFG path is executable, so
    # the vectors realize it exactly.
    result = _synthesize(lambda: EXIT_ARM_KERNELS[label], label)
    model = result.numerical_model.elaborate()
    realized = [_drive(model, list(vector))[1] for vector in EXIT_ARM_VECTORS]
    assert min(realized) == result.latency[0] and len(set(realized)) > 1


def test_a_conditional_exit_holds_its_outputs_under_backpressure() -> None:
    kernel = LoopExitSlot()
    model = _synthesize(lambda: LoopExitSlot().__call__, "loop_exit_dwell").numerical_model.elaborate()
    for x, y in EMPTY_RET_VECTORS:
        model.set_inputs(x, y)
        model.tick(in_valid=True, out_ready=False)
        while not model.out_valid:
            model.tick(in_valid=False, out_ready=False)
        presented = model.output_values
        for _ in range(5):
            model.tick(in_valid=False, out_ready=False)
            assert model.out_valid and model.output_values == presented
        model.tick(in_valid=False, out_ready=True)
        assert model.in_ready and float(presented[0]) == kernel(x, y)


def test_a_kernel_with_an_empty_self_loop_returns_on_its_other_path() -> None:
    # A block that only jumps to itself is a nontermination only some inputs reach; it keeps its PC, which arm
    # resolution must not chase forever.
    def conditional_wait(flag: bool, x: int) -> int:
        if flag:
            while x == x:
                pass
        return x

    result = holoso.synthesize(conditional_wait, default_options(_FMT), name="conditional_wait")
    model = result.numerical_model.elaborate()
    (value,) = model.run(False, 7)
    assert isinstance(value, IntValue) and int(value) == 7
    model.set_inputs(True, 7)
    model.tick(in_valid=True, out_ready=True)
    for _ in range(result.latency[0] + 16):
        model.tick(in_valid=False, out_ready=True)
        assert not model.in_ready and not model.out_valid, "the self-loop must hold the transaction"
    model.reset()
    (value,) = model.run(False, 11)
    assert isinstance(value, IntValue) and int(value) == 11


def test_branches_left_without_work_take_no_cycles() -> None:
    # Both arms of each branch reach the same exit once their empty blocks are resolved, so the branches fold into jumps
    # and then take no PCs themselves.
    def passthrough(x: int, skip: bool, enabled: bool) -> int:
        if skip:
            return x
        if enabled:
            return x
        return x

    result = holoso.synthesize(passthrough, default_options(_FMT), name="passthrough")
    assert result.latency == (1, 1)
    model = result.numerical_model.elaborate()
    for skip in (False, True):
        for enabled in (False, True):
            (value,) = model.run(7, skip, enabled)
            assert isinstance(value, IntValue) and int(value) == 7
