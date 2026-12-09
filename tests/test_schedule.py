"""Unit tests for pipelined scheduling, register allocation, and LIR construction."""

import itertools
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from holoso._backend.html._residence import residence
from holoso import (
    FloatFormat,
    FloatValue,
    IAddsOptions,
    IMulsOptions,
    OperatorOptions,
    Options,
    synthesize,
)
from holoso._eel import lower
from holoso._lir import (
    BoolOperand,
    BoolRegRef,
    Branch,
    Jump,
    Lir,
    LirBlock,
    PooledScheduledOp,
    RegRef,
    Exit,
    ScheduledOp,
    Boundary,
    WideConstRef,
    landing_cycle,
    read_cycle,
    read_sources_per_port,
)
from holoso._lir._ir import (
    Early,
    InPlace,
    WideCopy,
    exits,
    flipped,
    successor_blocks,
    successor_local_cycle,
)
from holoso._util import Relation
from holoso._mir import Mir, MirOptions, MirJump, lower as lower_to_mir, successors as mir_successors
from holoso._mir._ir import MirBuilder
from holoso._operators import (
    BoolAndPrimitive,
    BoolInversion,
    FAddPrimitive,
    FCmpPrimitive,
    FDivPrimitive,
    FloatSignControl,
    FMinPrimitive,
    FMulPrimitive,
    SelectPrimitive,
)
from holoso._operators._float import FAddOperator, FCmpOperator, FDivsqrtOperator, FMulOperator
from ._modelref import default_ifmt, block_makespan, build_lir, build_model, FROZEN_TUNING
from holoso._type import BoolType
from holoso._value import ScalarValue

from ._modelref import (
    early_install,
    build_model_and_interpreter,
    instantiated_modules,
    mir_options,
    staged_fadd_options,
    ChainedSlots,
    COMPARATOR_OP_CASES,
    COMPARATOR_OPTIONS_CASES,
    default_mir,
    default_options,
    DEFAULT_UNROLL_MAX_TRIPS,
    diamond_then_loop_kernel,
    OperatorCase,
    OptionsCase,
    overlap_dead_arm_spill_kernel,
    overlap_div_err_kernel,
    overlap_spill_kernel,
    PIPELINE_OP_CASES,
    EXIT_ARM_VECTORS,
    InputLatchSelect,
    else_exit,
    nested_exit,
    then_exit,
    SelectHold,
)
from . import _options as lean
from ._public import divsqrt_builds, instance_count, issues, landings, register_counts

FMT = FloatFormat(6, 18)

_EXAMPLES_DIR = str(Path(__file__).resolve().parents[1] / "examples")


@pytest.fixture(autouse=True, scope="module")
def _examples_on_path() -> Iterator[None]:
    sys.path.insert(0, _EXAMPLES_DIR)
    yield
    sys.path.remove(_EXAMPLES_DIR)


OPTIONS = Options(
    operator=OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fmul_ilog2=lean.fmul_ilog2(),
        fcmp=lean.fcmp(),
    ),
    ffmt=FMT,
    wmultiplier=18,
)
OPS = mir_options(OPTIONS)
_FROZEN_OPTIONS = replace(
    OPTIONS, regalloc_effort=FROZEN_TUNING.effort, regalloc_register_price=FROZEN_TUNING.register_price
)
_RELATIONS = ("<", "≤", ">", "≥", "==", "≠")
_FETCH_LAG = 2  # the datapath lag the tests schedule against: one less than the 3-stage control fetch they build


def _run(
    target: Callable[..., object],
    ops: MirOptions = OPS,
    fmt: FloatFormat = FMT,
) -> Mir:
    return lower_to_mir(lower(target, DEFAULT_UNROLL_MAX_TRIPS).hir, ops)


def _block_ops(block: LirBlock) -> list[ScheduledOp]:
    return [*block.ops, *block.inline_ops]


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_two_comparisons_in_a_block_serialize_on_the_shared_comparator(config: OperatorCase) -> None:
    # Regression: a chained comparison (here `lo < x < hi`) puts two comparator firings with distinct operand
    # pairs in one block. The single pooled comparator instance serves one firing per initiation interval, so the
    # two must issue on distinct cycles. Before the contention rule the scheduler let both issue on the same cycle
    # -> they collided on the single comparator (one read the other's operands), corrupting the result in the RTL
    # while the model still passed.
    def f(x: float, lo: float, hi: float) -> float:
        return 0.0 if lo < x < hi else x

    lir = build_lir(_run(f, config.make_mir(FMT)), f"deadband_{config.label}")
    firings = [(block, op) for block in lir.blocks for op in block.ops if op.inst.operator.name == "fcmp"]
    assert len(firings) == 2 and len({op.inst for _, op in firings}) == 1
    # Instance contention spaces them by the comparator's initiation interval of one: no collision and no idle step.
    assert sorted(lir.block_base[block.index] + op.issue_cycle for block, op in firings) == [0, 1]


def test_entry_branch_on_resident_condition_skips_the_drained_boundary() -> None:
    # Regression (terminator read-floor): an entry block that branches on a RESIDENT live-in condition -- here a
    # persistent boolean state, the uart_rx / majority_voter entry shape -- shrinks its terminator to the issue-side
    # envelope. The condition is resident from the block's first cycle, so the branch needs no drain; pinning the
    # terminator to the drained boundary instead would push every downstream block's base a cycle late, which the
    # term_offset assertion below catches.
    class _EntryStateBranch:
        def __init__(self) -> None:
            self._armed = False

        def step(self, a: float, b: float) -> float:
            if self._armed:
                r = a / b  # a non-speculatable arm keeps this a real branch, not an if-converted select
            else:
                r = a + b
            self._armed = a > b
            return r

    lir = build_lir(_run(_EntryStateBranch().step), "entry_state_branch")
    entry = lir.blocks[0]
    assert isinstance(entry.terminator, Branch)
    assert not entry.ops and not entry.inline_ops
    # The op-less entry rides the issue-side envelope floor (1), strictly below the drain (4) a pin would charge. Only
    # the ENTRY needs that floor: the sequencer's accept hold (pc==0) precedes the branch redirect, so an entry branch
    # cannot settle at PC 0 (the non-entry dual is the next test).
    assert entry.term_offset == 1
    assert entry.term_offset < landing_cycle(block_makespan(entry), lir.fetch_lag)


def test_non_entry_branch_on_resident_condition_redirects_at_its_base() -> None:
    # The dual of the entry test: a NON-entry block that branches on a resident condition may redirect at its OWN base
    # PC (only the entry is barred, by the accept hold), so an op-less such block drains nothing (term_offset 0),
    # recovering a cycle the hardcoded envelope floor=1 would otherwise charge (uart_tx's idle not-busy arm block).
    # Crash-before: the floor pinned every overlapping branch, entry or not, to >= 1.
    class _NestedResidentBranch:
        def __init__(self) -> None:
            self._armed = False

        def step(self, p: bool, q: bool, a: float, b: float) -> float:
            if self._armed:  # entry branch on the resident boolean state
                if q:  # non-entry branch on the resident input q; division arms keep it a real branch, not a select
                    r = a / b
                else:
                    r = b / a
            else:
                r = a + b
            self._armed = p
            return r

    lir = build_lir(_run(_NestedResidentBranch().step), "nested_resident_branch")
    entry = lir.blocks[0]
    assert isinstance(entry.terminator, Branch) and entry.term_offset == 1  # the entry still cannot redirect at PC 0
    non_entry_empty_branches = [
        b
        for b in lir.blocks
        if isinstance(b.terminator, Branch) and b.index != lir.entry and not (b.ops or b.inline_ops or b.copies)
    ]
    assert non_entry_empty_branches, "the kernel shape no longer exercises a non-entry empty branch block"
    for b in non_entry_empty_branches:
        assert b.term_offset == 0, f"block {b.index}: a non-entry empty resident-condition branch did not reach 0"


def test_resident_bound_inline_select_lands_combinationally() -> None:
    # Regression (the uart_rx block-leading select defect): a select is a combinational mux written into the register
    # array directly, so its WIDE result lands at commit + fetch_lag + READ_FIRST_EDGE -- the same combinational landing
    # as any result. Here the condition is a resident boolean state and both arms are resident (an input and the state
    # itself), so the select issues at its block's first cycle; landing it any later would push its result a cycle late.
    class _ResidentSelect:
        def __init__(self) -> None:
            self._armed = False

        def step(self, c: float, d: float) -> float:
            r = c if self._armed else d  # condition (state) and both arms are resident -> the select binds nothing
            self._armed = c > d
            return r

    lir = build_lir(_run(_ResidentSelect().step), "resident_select")
    selects = [
        (block, op)
        for block in lir.blocks
        for op in block.inline_ops
        if isinstance(op.primitive, SelectPrimitive) and op.primitive.scalar_type.is_wide
    ]
    assert len(selects) == 1
    block, op = selects[0]
    assert op.issue_cycle == 0  # resident operands impose no edge -> the select issues at the block's first cycle
    base = lir.block_base[block.index]
    landing = base + landing_cycle(op.commit_cycle, lir.fetch_lag)
    assert isinstance(op.write.dst, RegRef), "the select's result is a wide float, not a boolean"
    assert landing in residence(lir)[op.write.dst]  # the result is live on its true landing


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_overlap_keeps_error_op_diagnostic_latch_in_frame(config: OperatorCase) -> None:
    # Regression (review round 3, Codex P1): a division (the error-bearing op) whose result spills past a SHRUNK
    # terminator latches err_pc as pc-fetch_lag when its write-enable EXECUTES -- fetch_lag fetch steps after its write
    # word. If the terminator redirected to the non-fall-through arm by then, err_pc captures the wrong (successor)
    # frame. The data write is unaffected (it still lands correctly), so only a step-accurate err_pc check sees it; the
    # shrink floor must keep the err_pc latch in-block: term_offset >= the write word + fetch_lag for an error-bearing
    # op, which the LIR asserts as it is built. Crash-before: term_offset was the bare write word (one fetch_lag short),
    # so err_pc latched a redirected pc. This kernel reaches that floor in a shrunk branch block.
    lir = build_lir(_run(overlap_div_err_kernel, config.make_mir(FMT)), f"overlap_div_err_{config.label}")
    checked = False
    for block in lir.blocks:
        if not isinstance(block.terminator, Branch):
            continue
        for op in block.ops:
            # The division: its err diagnostic latch must not cross the terminator.
            if op.inst.operator.error_ports:
                assert block.term_offset < landing_cycle(block_makespan(block), lir.fetch_lag)  # corner: block shrinks
                checked = True
    assert checked, "the error-bearing division did not land in a shrinkable branch block: corner not exercised"


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_spilled_result_landings_match_the_numerical_model(config: OperatorCase) -> None:
    # Regression (HTML report exactness): a result spilling past an overlap-shrunk terminator lands in EVERY successor
    # arm, exactly where the numerical model re-keys its in-flight write at the redirect. write_landing_pcs -- which
    # the liveness, the HTML schedule, and the write-timeline test helper all stamp through -- must
    # reproduce those PCs on every path, not the linear fall-through frame alone. Crash-before: the old stamping omitted
    # the non-fall-through arm's landing, so the predicted set was a strict subset of the model's actual writes (the
    # report drew the spilled value's residence on the wrong arm). Tied directly to the cosim oracle: every register the
    # model writes is an op result here or an input, which lands on PC 1, so predicted landings must match it exactly.
    from holoso._backend.numerical import NumericalSimulator

    class _Recorder(NumericalSimulator):
        def __init__(self, lir: Lir) -> None:
            super().__init__(lir)
            self.writes: dict[tuple[str, int], set[int]] = {}

        def _write(self, dst: object, value: object) -> None:
            key = (type(dst).__name__, dst.index)  # type: ignore[attr-defined]
            self.writes.setdefault(key, set()).add(self._pc)
            super()._write(dst, value)  # type: ignore[arg-type]

    vectors = [(0.5, 2.0, 1.5), (2.0, 0.5, 1.5), (1.0, 1.0, 1.0), (0.5, 0.0, 1.5), (3.0, 1.0, 2.0), (1.0, 3.0, 0.0)]
    for kernel, name in [
        (overlap_spill_kernel, "overlap_spill"),
        (overlap_dead_arm_spill_kernel, "dead_arm_spill"),
        (overlap_div_err_kernel, "overlap_div_err"),
    ]:
        lir = build_lir(_run(kernel, config.make_mir(FMT)), f"{name}_{config.label}")
        # These kernels write every register through an operation or an input load (no copies/installs/state), so the
        # model's writes are exactly the op-result landings beside the inputs -- the cleanest tie to write_landing_pcs.
        assert not any(block.copies for block in lir.blocks)
        assert not lir.wide_state_slots and not lir.bool_state_slots
        predicted: dict[tuple[str, int], set[int]] = {
            (type(load.dst).__name__, load.dst.index): {1} for load in lir.inputs
        }
        multi_arm = 0
        for block in lir.blocks:
            for op in _block_ops(block):
                for write in op.writes:
                    pcs = lir.write_landing_pcs(block, op)
                    predicted.setdefault((type(write.dst).__name__, write.dst.index), set()).update(pcs)
                    multi_arm += len(pcs) > 1
        assert multi_arm > 0, f"{name}: no result spills into multiple arms -- the regression is vacuous"
        actual: dict[tuple[str, int], set[int]] = {}
        sim = _Recorder(lir)
        for x, y, z in vectors:  # the vectors drive BOTH arms, so the union covers every arm a spill lands in
            sim.reset()
            sim.writes = {}
            sim.run(x, y, z)
            for key, landed in sim.writes.items():
                actual.setdefault(key, set()).update(landed)
        assert predicted == actual, f"{name}: write_landing_pcs {predicted} != model writebacks {actual}"


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_overlapping_loop_kernel_landings_are_real_model_writes(config: OperatorCase) -> None:
    # recip_newton is a real LOOP kernel: its header branch drains exactly AT the drained boundary -- a naturally tight
    # boundary -- so the loop does not software-pipeline its terminator (the synthetic overlap_spill_kernel above
    # carries the shrunk-terminator SPILLS). The diagnostics still run through
    # write_landing_pcs on this real, non-synthetic layout where every op result lands in-block. With loop-carried
    # copies the model also writes registers via installs, so strict equality does not apply -- but every op-result
    # landing write_landing_pcs predicts must be a real register write the model performs on some path.
    # A subset tie to the cosim oracle, guarding against a regression that mis-frames the in-block landing.
    from recip_newton import NewtonReciprocal
    from holoso._backend.numerical import NumericalSimulator

    class _Recorder(NumericalSimulator):
        def __init__(self, lir: Lir) -> None:
            super().__init__(lir)
            self.writes: dict[int, set[int]] = {}

        def _write(self, dst: object, value: object) -> None:
            if isinstance(dst, RegRef):
                self.writes.setdefault(dst.index, set()).add(self._pc)
            super()._write(dst, value)  # type: ignore[arg-type]

    lir = build_lir(_run(NewtonReciprocal().__call__, config.make_mir(FMT)), f"recip_newton_{config.label}")
    assert any(
        isinstance(block.terminator, Branch)
        and block.term_offset == landing_cycle(block_makespan(block), lir.fetch_lag)
        for block in lir.blocks
    ), "recip_newton's header branch did not drain at the tight boundary: the real-kernel layout changed"
    predicted: dict[int, set[int]] = {}
    for block in lir.blocks:
        for op in _block_ops(block):
            for write in op.writes:
                if isinstance(write.dst, RegRef):
                    predicted.setdefault(write.dst.index, set()).update(lir.write_landing_pcs(block, op))
    sim = _Recorder(lir)
    actual: dict[int, set[int]] = {}
    for seed in [0.5, 1.5, 2.5, 0.25, 1.0]:  # in-domain seeds (the Newton iteration converges for x < 3)
        sim.reset()
        sim.writes = {}
        sim.run(seed)
        for index, pcs in sim.writes.items():
            actual.setdefault(index, set()).update(pcs)
    for index, pcs in predicted.items():
        assert pcs <= actual.get(
            index, set()
        ), f"reg {index}: landings {sorted(pcs)} not all model writebacks {sorted(actual.get(index, set()))}"


def test_bool_only_block_drains_at_the_work_boundary() -> None:
    # A drained block that does WORK carrying only boolean values at its boundary lands at landing_cycle(makespan) (the
    # one bank-independent drain). The drain distinction that remains is the install's SOURCE, not its bank: a tail
    # INSTALL whose source is the block's own LAST work reads-first one step past the work makespan (its
    # block_makespan absorbs the +1), so it drains one step LATER than a settled-source install that fires
    # combinationally at the work makespan. Crash-before: a drain that ignored the install source would land a
    # last-work copy one PC before its read-first lands.

    def is_bool_only(block: LirBlock) -> bool:
        return not any(isinstance(c, WideCopy) for c in block.copies) and not any(
            isinstance(w.dst, RegRef) for op in _block_ops(block) for w in op.writes
        )

    # phase_frequency_detector is a single-block all-boolean kernel: its Ret does real boolean WORK (makespan > 0) and
    # installs nothing, so it drains at the work boundary (distinct from a pure-drain Ret, whose resident output needs
    # no boundary at all -- covered separately).
    from phase_frequency_detector import PhaseFrequencyDetector  # noqa: PLC0415

    pfd = build_lir(_run(PhaseFrequencyDetector().__call__), "pfd_bool_drain")
    pfd_ret = next(block for block in pfd.blocks if exits(block.terminator))
    assert (
        is_bool_only(pfd_ret) and not pfd_ret.copies and block_makespan(pfd_ret) > 0
    ), "pfd Ret: bool work, no install"
    assert pfd_ret.term_offset == landing_cycle(block_makespan(pfd_ret), pfd.fetch_lag)

    # An install-bearing bool-only block's drain tracks its install's SOURCE. A source SETTLED at block entry (here an
    # input) needs no read-first sampling: the install fires at the work makespan and the block drains at
    # landing_cycle(makespan); a source the block computes lands at its producer instead (the wide copy that must
    # stay, a negated one, pins the pushed drain in test_install_landing). The residual install is forced by
    # `return r, a` keeping the c-false arm live past the merge so it cannot coalesce onto the phi register;
    # if-conversion is disabled so the diamond stays a real branch rather than collapsing to a select.

    def bool_install_blocks(lir: Lir) -> list[LirBlock]:
        return [b for b in lir.blocks if b.copies and is_bool_only(b)]

    def resident_source_install(a: bool, b: bool, c: bool) -> tuple[bool, bool]:
        r = a  # the c-false arm is the INPUT a (resident at block entry), returned so it cannot coalesce
        if c:
            r = a and b
        return r, a

    resident_lir = build_lir(_run(resident_source_install, replace(OPS, ifconv_max_ops=0)), "resident_source_install")
    resident = bool_install_blocks(resident_lir)
    input_regs = {load.dst for load in resident_lir.inputs}
    assert resident and all(
        w.source.source in input_regs for b in resident for w in b.copies
    ), "no input-sourced bool install to exercise the unpushed drain"
    for block in resident:
        assert block_makespan(block) == 0, "a settled source must not push the empty block's makespan"
        assert block.term_offset == landing_cycle(
            block_makespan(block), _FETCH_LAG
        ), "a settled-source bool install fires at the work makespan and drains at its read-first landing"


def test_entry_block_reclaims_its_first_control_word() -> None:
    # An inline op reads combinationally (latency 0), so the entry block's first boolean operation
    # issues on block-local cycle 0 and FIRES on executing step 0 -- reclaiming `ucode[0]`. Crash-before: the cycle-1
    # scheduler start and the inline latency of 1 together pushed the first op two steps late, to executing step 2.
    from quadrature_encoder import QuadratureEncoder

    lir = build_lir(_run(QuadratureEncoder().__call__), "quad_reclaim")
    entry = next(block for block in lir.blocks if lir.block_base[block.index] == 0)
    first = min(entry.inline_ops, key=lambda op: op.issue_cycle)
    assert first.issue_cycle == 0, "entry block's first inline op did not reclaim ucode[0]"


def test_entry_state_liveout_producer_reclaims_cycle_0() -> None:
    # An entry-block inline op producing a persistent-state live-out issues on cycle 0 like any other, reclaiming
    # `ucode[0]`. It is safe because the backend gates every operator's `in_valid` with `transacting` (the idle
    # re-fetch commits nothing) and the state write lands at pc >= fetch_lag, never the held pc 0 -- the
    # `latching_fault_register` example is the end-to-end check. This pins that the state-bearing producer issues on
    # cycle 0, the same as its stateless twin.
    class _Stateful:
        def __init__(self) -> None:
            self._s = False

        def __call__(self, a: bool, b: bool) -> bool:
            prev = self._s
            self._s = a and b  # the new state is a combinational inline op in the entry block
            return prev

    def _stateless(a: bool, b: bool) -> bool:
        return a and b

    stateful = build_lir(_run(_Stateful().__call__), "dwell_stateful")
    stateless = build_lir(_run(_stateless), "dwell_stateless")
    sf = min(op.issue_cycle for block in stateful.blocks for op in block.inline_ops)
    sl = min(op.issue_cycle for block in stateless.blocks for op in block.inline_ops)
    assert sl == 0, "a stateless entry inline op should reclaim ucode[0]"
    assert sf == 0, "an entry inline op producing a persistent-state live-out issues on cycle 0, reclaiming ucode[0]"


def test_coalesced_install_block_pays_no_spurious_install_drain() -> None:
    # Coalesced-install fixpoint: a phi-arm predecessor whose every arm coalesces onto the merged register installs
    # nothing, so the +1 install makespan the CFG-shape predicate would assign is spurious and must be dropped. The two
    # arms of this division diamond each produce a fresh quotient that coalesces into the merged phi register (zero
    # install copies), yet each arm block is a CFG phi-arm predecessor. Crash-before: each arm block's makespan carried
    # a spurious +1 install step, inflating its drain and last_pc; pass-after: makespan equals the work makespan.
    def div_diamond(x: float, y: float) -> float:
        if x > y:
            r = x / y
        else:
            r = y / x
        return r

    lir = build_lir(_run(div_diamond), "div_diamond")
    arms = [b for b in lir.blocks if b.ops and not b.copies and isinstance(b.terminator, Jump)]
    assert len(arms) == 2, "the division diamond must leave two coalesced arm blocks"
    for block in arms:
        last_commit = max(op.commit_cycle for op in _block_ops(block))
        assert block.term_offset == landing_cycle(
            last_commit, lir.fetch_lag
        ), "a coalesced-install arm block paid a spurious +1 install drain"


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_empty_merge_block_is_threaded_into_its_successor(config: OperatorCase) -> None:
    # Empty merge-block elimination: a non-convertible diamond (a variable-divisor division) whose merge feeds a
    # following loop leaves an empty pass-through merge -- only the merged phi and a Jump, predecessors the two
    # jump-terminated diamond arms. Merge threading eliminates it, composing the diamond's phi arms into the loop
    # header's init arm. Crash-before (no merge threading): that empty Jump merge survives. The bit-exact RTL check of
    # the resulting three-arm loop-header phi is the cosim twin (test_cosim.py test_cosim_diamond_then_loop).
    mir = _run(diamond_then_loop_kernel, config.make_mir(FMT))
    lir = build_lir(mir, f"diamond_then_loop_{config.label}")
    by_id = {block.id: block for block in mir.blocks}
    preds: dict[int, list[int]] = {block.id: [] for block in mir.blocks}
    for block in mir.blocks:
        for target in mir_successors(block):
            preds[target].append(block.id)
    survivors = [
        block
        for block in mir.blocks
        if not block.operations
        and isinstance(block.terminator, MirJump)
        and preds[block.id]
        and all(isinstance(by_id[pred].terminator, MirJump) for pred in preds[block.id])
    ]
    assert not survivors, "an empty pass-through merge block survived; merge threading did not fire"
    model = build_model(lir)
    for x, y in [(7.0, 2.0), (2.0, 7.0), (100.0, 3.0), (0.5, 4.0)]:
        (got,) = model.run(x, y)
        assert math.isclose(float(got), diamond_then_loop_kernel(x, y), rel_tol=1e-2)


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_spill_carry_reads_at_the_model_landing_pc_not_one_cycle_late(config: OperatorCase) -> None:
    # Regression (P3a): the scheduler's cross-block spill carry (block_inflight / the scheduler's livein_landing) must
    # place a spilled result at the SAME absolute PC the numerical model writes it -- both Lir.write_landing_pcs and
    # _trace_cycle map a block-local landing to block_base[arm] + (landing - term_offset - 1). The scheduler used its
    # own land - term_offset frame, one PC later, so reservation and read-gating ran on a second coordinate contract.
    # An arm whose ONLY constraint on its consumer is the spilled operand reads it as early as the latch-free wide read
    # allows: read == landing when the spill lands late enough, or landing+1 when it lands so early that the fetch_lag
    # read offset (issue + fetch_lag, issue >= 0) caps how early the consumer can read it (the consumer still issues
    # optimally, so no latency is lost). So tightness here is read_pc in {landing, landing+1}; a real coordinate-frame
    # regression (the historical land - term_offset +1 bug) would push every read to landing+2.
    for kernel, name in [(overlap_spill_kernel, "overlap_spill"), (overlap_dead_arm_spill_kernel, "dead_arm_spill")]:
        lir = build_lir(_run(kernel, config.make_mir(FMT)), f"{name}_{config.label}")
        by_index = {block.index: block for block in lir.blocks}
        spilled_any = False
        tight = 0
        for block in lir.blocks:
            if not isinstance(block.terminator, Branch) or block.term_offset >= landing_cycle(
                block_makespan(block), lir.fetch_lag
            ):
                continue
            for op in block.ops:
                for write in op.writes:
                    if not isinstance(write.dst, RegRef):
                        continue
                    landing_pcs = lir.write_landing_pcs(block, op)
                    if len(landing_pcs) <= 1:
                        continue  # not a multi-arm spill
                    spilled_any = True
                    for arm in successor_blocks(block.terminator):
                        arm_block = by_index[arm]
                        base = lir.block_base[arm_block.index]
                        arm_landing = next(
                            (pc for pc in landing_pcs if base <= pc <= base + arm_block.term_offset), None
                        )
                        if arm_landing is None:
                            continue
                        # Match the consumer by the spilled register index. A later value time-sharing the register
                        # would also land >= arm_landing, so this can never produce a false SAFETY pass; the TIGHTNESS
                        # equality is the genuine spill consumer (empirically the only read at exactly arm_landing).
                        for consumer in arm_block.ops:
                            for operand in consumer.operands:
                                if not (isinstance(operand.source, RegRef) and operand.source.index == write.dst.index):
                                    continue
                                read_pc = read_cycle(base + consumer.issue_cycle, lir.fetch_lag)
                                # SAFETY: never read the in-flight value before it physically lands -- an under-
                                # reservation reads stale data, a miscompile the model shares (cosim cannot catch it).
                                assert (
                                    read_pc >= arm_landing
                                ), f"{name}: reg{write.dst.index} read {read_pc} < landing {arm_landing}"
                                tight += arm_landing <= read_pc <= arm_landing + 1
        assert spilled_any, f"{name}: no multi-arm spill -- the overlap corner is not exercised"
        # TIGHTNESS: the read-gated arm reads the spill within one PC of its model landing (latch-free: landing or
        # landing+1, one coordinate contract). A land - term_offset frame regression would push every read to landing+2.
        assert (
            tight > 0
        ), f"{name}: no consumer reads a spilled value within one PC of its model landing (frame off by one)"


def test_residence_tint_is_path_exact_across_a_merge() -> None:
    # Regression (review P1, all three reviewers): the report's residence tint was not path-exact. Three manifestations,
    # all fixed: (a) a single global _residence_rows collapsed a register's def/use across mutually-exclusive arms, so a
    # value live on two arms that rejoin at a merge had its lower-addressed arm truncated by the other arm's landing
    # (live register tinted DEAD) -- fixed by per-block CFG residence (_cfg_residence); (b) the read-first `<=` bounds
    # in _residence_rows and the upward-exposed test treated a read on a value's own landing PC as reading the PRIOR
    # occupant, painting a register's residence spuriously back toward the block entry (dead register tinted LIVE) --
    # fixed by the write-then-read strict `<`; (c) a pc-gated install (a phi copy, a boolean write, or an early slot
    # writeback) was tinted at its FIRE step, one cycle before the model commits it -- fixed by routing both
    # the model and the diagnostic through `install_landing` (fire + 1), while a boundary slot install is read-first
    # at the boundary. Tied to the model oracle in BOTH banks: the liveness must equal the union over both
    # branch arms (or, for the loop kernel, the executed trace) of the model's per-path residence, computed with an
    # INDEPENDENT write-then-read liveness that does not share _residence_rows' rule. Crash-before: false-arm mid-rows
    # missing, pre-landing rows spuriously present, and -- for the install skew -- recip_newton's wide phi copies tinted
    # at their fire PC instead of their landing PC and bool_write_merge's boolean write tinted at its fire step instead
    # of its landing.
    from holoso._lir._ir import WideOperand
    from holoso._backend.numerical import NumericalSimulator

    from recip_newton import NewtonReciprocal  # noqa: PLC0415 (example kernels live under examples/)

    # w spills from the entry into BOTH arms and is read after the merge
    def join_spill(x: float, y: float, z: float) -> float:
        w = (x * z + y) * z + y
        if x < y:
            a = z + 1.0
        else:
            a = z / (y + 1.0)  # the division keeps this a real branch (not if-converted)
        return w + a

    # the merged value is produced in each arm (no entry spill), read after the merge
    def phi_merge(x: float, y: float) -> float:
        if x < y:
            a = x + 1.0
        else:
            a = x / (y + 1.0)
        return a * 2.0

    # a boolean phi whose else arm reads the value inverted -> a non-coalesced bool_write
    def bool_write_merge(x: float, y: float) -> tuple[bool, float]:
        p = x < y
        if x < 1.0:
            c = p
            d = x / (y + 1.0)
        else:
            c = not p
            d = y * 2.0
        return c, d

    def halve_to_unit(x: float) -> float:  # the transaction ends on the loop header's branch arm
        while x > 1.0:
            x = x * 0.5
        return x

    class _Trace(NumericalSimulator):
        def __init__(self, lir: Lir) -> None:
            super().__init__(lir)
            self.reads: set[int] = set()
            self.writes: set[int] = set()
            self.bool_reads: set[int] = set()
            self.bool_writes: set[int] = set()
            self.branch_read: tuple[int, int] | None = None  # (term_pc, cond index) read by this tick's redirect

        def tick(self, in_valid: bool, out_ready: bool) -> None:
            # The redirect samples a Branch condition directly out of bregs in _next_pc (not via _read), at the
            # terminator PC before the PC advances; capture it so the oracle counts that read at term_pc.
            terminator = self._terminators.get(self._pc)
            self.branch_read = (self._pc, terminator.cond.index) if isinstance(terminator, Branch) else None
            super().tick(in_valid, out_ready)

        def _read(self, operand: WideOperand | BoolOperand) -> ScalarValue:
            if isinstance(operand, WideOperand):
                if isinstance(operand.source, RegRef):
                    self.reads.add(operand.source.index)
            elif isinstance(operand.source, BoolRegRef):
                self.bool_reads.add(operand.source.index)
            return super()._read(operand)

        def _write(self, dst: object, value: object) -> None:
            if isinstance(dst, RegRef):
                self.writes.add(dst.index)
            elif isinstance(dst, BoolRegRef):
                self.bool_writes.add(dst.index)
            super()._write(dst, value)  # type: ignore[arg-type]

    def model_residence(lir: Lir, vectors: list[tuple[float, ...]]) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
        wide: dict[int, set[int]] = {}
        boolean: dict[int, set[int]] = {}
        for vec in vectors:
            sim = _Trace(lir)
            sim.reset()
            sim.set_inputs(*vec)
            steps: list[tuple[int, frozenset[int], frozenset[int], frozenset[int], frozenset[int]]] = []

            def tick(in_valid: bool, out_ready: bool) -> None:
                sim.reads, sim.writes, sim.bool_reads, sim.bool_writes = set(), set(), set(), set()
                sim.tick(in_valid, out_ready)
                if sim.branch_read is not None:  # the redirect read the condition at term_pc, before this tick's _apply
                    term_pc, cond = sim.branch_read
                    steps.append((term_pc, frozenset(), frozenset(), frozenset({cond}), frozenset()))
                steps.append(
                    (
                        sim._pc,
                        frozenset(sim.reads),
                        frozenset(sim.writes),
                        frozenset(sim.bool_reads),
                        frozenset(sim.bool_writes),
                    )
                )

            tick(True, False)
            guard = 0
            while not sim.out_valid and guard < 100_000:
                tick(False, False)
                guard += 1
            sim.reads, sim.bool_reads = set(), set()
            _ = sim.output_values  # the output taps read their registers at the boundary PC
            exit_terminator = sim._terminators.get(sim._pc)
            if isinstance(exit_terminator, Branch):  # out_valid itself reads a conditional exit's condition
                sim.bool_reads.add(exit_terminator.cond.index)
            pc, rd, wr, brd, bwr = steps[-1]
            steps[-1] = (pc, rd | frozenset(sim.reads), wr, brd | frozenset(sim.bool_reads), bwr)
            live: frozenset[int] = frozenset()
            blive: frozenset[int] = frozenset()
            # Backward per-path liveness in the model's write-then-read order (a write lands then is read at the same
            # PC), so a read on a value's landing reads THAT value, not the prior occupant: kill the carry with the
            # write AFTER folding in the read. A def cell is resident even if its value is never read (it occupies the
            # register that cycle). Crucially this oracle does NOT share _residence_rows' rule, so it is an independent
            # check -- the buggy `<=` and fire-step-install variants over-tint against it.
            for step_pc, reads, writes, breads, bwrites in reversed(steps):
                for reg in reads | live | writes:
                    wide.setdefault(reg, set()).add(step_pc)
                for reg in breads | blive | bwrites:
                    boolean.setdefault(reg, set()).add(step_pc)
                live = (reads | live) - writes
                blive = (breads | blive) - bwrites
        return wide, boolean

    cases: list[tuple[str, Lir, list[tuple[float, ...]]]] = [
        ("join_spill", build_lir(_run(join_spill), "join_spill"), [(0.5, 2.0, 1.5), (2.0, 0.5, 1.5)]),
        ("phi_merge", build_lir(_run(phi_merge), "phi_merge"), [(0.5, 2.0), (2.0, 0.5)]),
        (
            "bool_write_merge",
            build_lir(_run(bool_write_merge), "bool_write_merge"),
            [(0.5, 2.0), (2.0, 0.5)],
        ),
        # recip_newton is a real overlapping LOOP kernel with two non-coalesced wide phi copies (the install skew site);
        # its internal iteration covers the loop body, and the seed converges for a < 3.
        (
            "recip_newton",
            build_lir(_run(NewtonReciprocal().__call__), "recip_newton"),
            [(0.5,), (1.5,), (2.5,)],
        ),
        ("nested_exit", build_lir(_run(nested_exit), "nested_exit"), list(EXIT_ARM_VECTORS)),
        ("loop_exit", build_lir(_run(halve_to_unit), "loop_exit"), [(0.5,), (3.0,), (9.0,)]),
    ]
    for name, lir, vectors in cases:
        last = lir.last_pc
        # No upper clip beyond the grid; deliberately NO lower clip, so a spurious pre-landing row (e.g. PC 0, the bug
        # the strict-`<` upward rule fixes) would surface as a mismatch rather than being silently discarded.
        model_wide, model_bool = model_residence(lir, vectors)
        for bank, model_bank in ((RegRef, model_wide), (BoolRegRef, model_bool)):
            tint = {
                reg.index: {pc for pc in rows if pc <= last}
                for reg, rows in residence(lir).items()
                if isinstance(reg, bank)
            }
            tint = {index: rows for index, rows in tint.items() if rows}
            model = {index: {pc for pc in rows if pc <= last} for index, rows in model_bank.items()}
            model = {index: rows for index, rows in model.items() if rows}
            assert tint == model, f"{name}: residence tint {tint} != model per-path residence {model}"
        # Convention-independent invariant (catches the same-PC def+use over-tint in either bank): no register holds a
        # live value before the program's first executing step.
        for any_reg, any_rows in residence(lir).items():
            assert min(any_rows) >= 1, f"{name}: {any_reg} tinted resident at PC {min(any_rows)} < 1"


def test_state_slot_residence_matches_the_model_under_carry() -> None:
    # Regression (review): slot registers carry values across transactions, which the stateless oracle above never
    # sees. A boundary install writes on the accepted-output edge after every read on the exit PC; a slot's old value
    # is live only while something reads it; a slot committing early carries to the exit only while the next
    # transaction reads it. Ties the liveness of every slot register to a STEADY-STATE model oracle:
    # back-to-back transactions, backward write-then-read liveness over the concatenated trace, residence unioned by
    # PC over the middle transactions.
    from holoso._lir._ir import Branch, WideOperand
    from holoso._backend.numerical import NumericalSimulator

    class Delay:  # single-block wide boundary slot; the live-in is output-tapped at the boundary (read-first)
        def __init__(self) -> None:
            self._d = 0.0

        def __call__(self, x: float) -> float:
            prev = self._d
            self._d = x
            return prev

    class MBWide:  # multi-block wide boundary slot: a real branch (divide by a variable) carries _s to the Ret block
        def __init__(self) -> None:
            self._s = 0.0

        def __call__(self, x: float, y: float) -> float:
            out = self._s
            if x > 0.0:
                self._s = x + y
            else:
                self._s = x / y
            return out

    class BoolHold:  # multi-block boolean boundary slot; the live-in is output-tapped at the boundary (read-first)
        def __init__(self) -> None:
            self._f = False

        def __call__(self, x: float) -> tuple[bool, float]:
            out = self._f
            if x > 0.0:
                self._f = True
            else:
                self._f = x < -1.0
            return out, x + 1.0

    class Chain:  # a chained copy whose own old value is read last
        def __init__(self) -> None:
            self._a = 0.0
            self._b = 0.0

        def __call__(self, x: float) -> float:
            previous = self._a
            self._a = self._b
            self._b = x + 1.0
            return self._a * 2.0 + x * previous

    class Overwrite:  # slots overwritten from the input alone, in both banks, their old values read first
        def __init__(self) -> None:
            self._p = 0.0
            self._f = False

        def __call__(self, x: float) -> float:
            y = x + self._p if self._f else x
            self._p = x * 2.0 + 1.0
            self._f = x > 1.0
            return y

    class Conditional:  # a slot updated on one arm only (the division keeps the branch real)
        def __init__(self) -> None:
            self._s = 0.0

        def __call__(self, x: float, y: float) -> float:
            z = x + self._s
            if x > 0.0:
                self._s = x / y
            return z + y

    class Early:  # a slot latching an input ahead of the boundary
        def __init__(self) -> None:
            self._e = 0.0

        def __call__(self, x: float) -> float:
            z = x * self._e
            self._e = x
            return z * 3.0 + 1.0

    class BoolLatch:  # a one-cycle transaction: the boundary install shares the live-in's landing PC
        def __init__(self) -> None:
            self._f = False

        def __call__(self, b: bool) -> bool:
            prev = self._f
            self._f = b
            return prev

    class Swap:  # a one-cycle transaction where each slot register is read on the boundary PC by the other's install
        def __init__(self) -> None:
            self._a = 0.0
            self._b = 1.0

        def __call__(self, x: float) -> float:
            out = self._a
            self._a, self._b = self._b, self._a
            return out

    class BoolToggle:  # single-block boolean slot installed in place (_b <= ~_b), also read by the select
        def __init__(self) -> None:
            self._b = False

        def __call__(self, x: float) -> float:
            old = self._b
            self._b = not self._b
            return x if old else -x

    class BoolSpin:  # in-place boolean slot (_b <= ~_b) whose live-in is read ONLY by its own install (source aliases
        def __init__(self) -> None:  # the destination): the carry survives only if the boundary bundle is read-first
            self._b = False

        def __call__(self, x: float) -> float:
            self._b = not self._b
            return x if self._b else -x

    class _Trace(NumericalSimulator):
        def __init__(self, lir: Lir) -> None:
            super().__init__(lir)
            self.events: list[tuple[int, str | None, str | None, int | None]] = []  # (pc, r/w, f/b, index) in order
            self.branch: tuple[int, int] | None = None

        def tick(self, in_valid: bool, out_ready: bool) -> None:
            term = self._terminators.get(self._pc)
            self.branch = (self._pc, term.cond.index) if isinstance(term, Branch) else None
            super().tick(in_valid, out_ready)

        def _read(self, operand: WideOperand | BoolOperand) -> ScalarValue:
            source = operand.source
            if isinstance(operand, WideOperand):
                if isinstance(source, RegRef):
                    self.events.append((self._pc, "r", "f", source.index))
            elif isinstance(source, BoolRegRef):
                self.events.append((self._pc, "r", "b", source.index))
            return super()._read(operand)

        def _write(self, dst: object, value: object) -> None:
            if isinstance(dst, RegRef):
                self.events.append((self._pc, "w", "f", dst.index))
            if isinstance(dst, BoolRegRef):
                self.events.append((self._pc, "w", "b", dst.index))
            super()._write(dst, value)  # type: ignore[arg-type]

    # A step is (pc, float reads, float writes, bool reads, bool writes, read_first). read_first marks the boundary
    # install bundle, where the hardware reads every source then writes every destination on the boundary edge, so a
    # read outlives a same-register write (an in-place `b <= ~b` keeps its live-in); others are write-then-read
    # (a read on a value's landing reads the NEW value).
    Step = tuple[int, frozenset[int], frozenset[int], frozenset[int], frozenset[int], bool]

    def substeps(events: list[tuple[int, str | None, str | None, int | None]], read_first: bool) -> list[Step]:
        # Group a temporal event stream into one step per contiguous run at the same PC (a None-kind entry just marks a
        # PC visited, so a cycle that holds a value without touching it still contributes a step and fills the carry).
        out: list[Step] = []
        cur: int | None = None
        rf: set[int] = set()
        wf: set[int] = set()
        rb: set[int] = set()
        wb: set[int] = set()
        for pc, kind, bank, idx in events:
            if pc != cur:
                if cur is not None:
                    out.append((cur, frozenset(rf), frozenset(wf), frozenset(rb), frozenset(wb), read_first))
                cur, rf, wf, rb, wb = pc, set(), set(), set(), set()
            if idx is not None:
                assert kind is not None and bank is not None
                {("r", "f"): rf, ("w", "f"): wf, ("r", "b"): rb, ("w", "b"): wb}[(kind, bank)].add(idx)
        if cur is not None:
            out.append((cur, frozenset(rf), frozenset(wf), frozenset(rb), frozenset(wb), read_first))
        return out

    def model_slot_residence(
        lir: Lir, vectors: list[tuple[float, ...]]
    ) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
        transactions = 16
        fin = [load.dst.index for load in lir.wide_inputs]
        bin_ = [load.dst.index for load in lir.bool_inputs]
        sim = _Trace(lir)
        sim.reset()
        per_txn: list[list[Step]] = []
        for k in range(transactions):
            sim.set_inputs(*vectors[k % len(vectors)])
            # the accept-edge input load bypasses _write (it is not a writeback); model the lanes as defs at step 1
            events: list[tuple[int, str | None, str | None, int | None]] = [(1, "w", "f", i) for i in fin]
            events += [(1, "w", "b", i) for i in bin_]

            def run(in_valid: bool, out_ready: bool) -> None:
                sim.events = []
                sim.tick(in_valid, out_ready)
                if sim.branch is not None:  # the redirect samples the condition at term_pc, before this tick's _apply
                    events.append((sim.branch[0], "r", "b", sim.branch[1]))
                events.extend(sim.events)
                events.append((sim._pc, None, None, None))  # mark the landed PC visited even if it had no event

            run(True, False)
            guard = 0
            while not sim.out_valid and guard < 10_000:
                run(False, False)
                guard += 1
            sim.events = []
            _ = sim.output_values  # the output taps read their registers at the exit PC (write-then-read with them)
            events.extend(sim.events)
            exit_pc, exit_terminator = sim._pc, sim._terminators[sim._pc]
            if isinstance(exit_terminator, Branch):  # out_valid itself reads a conditional exit's condition
                events.append((exit_pc, "r", "b", exit_terminator.cond.index))
            steps = substeps(events, False)  # everything up to the accept edge is write-then-read
            sim.events = []
            sim.tick(False, True)  # accept: the boundary state install fires, then the PC advances and _apply runs
            # The boundary install is a READ-FIRST parallel bundle at the exit (read every source, then write every
            # destination), so it is split out and tagged; the trailing _apply is ordinary write-then-read.
            steps += substeps([e for e in sim.events if e[0] == exit_pc], True)
            steps += substeps([e for e in sim.events if e[0] != exit_pc], False)
            per_txn.append(steps)

        flat = [step for steps in per_txn for step in steps]
        wide: dict[int, set[int]] = {}
        boolean: dict[int, set[int]] = {}
        resid: list[tuple[int, frozenset[int], frozenset[int]]] = []
        live_f: frozenset[int] = frozenset()
        live_b: frozenset[int] = frozenset()
        for pc, rf, wf, rb, wb, read_first in reversed(flat):
            resid.append((pc, rf | live_f | wf, rb | live_b | wb))
            if read_first:  # read-then-write bundle: a read outlives a same-register write (the live-in survives)
                live_f = rf | (live_f - wf)
                live_b = rb | (live_b - wb)
            else:  # write-then-read landing: the write kills the carry, a read on the landing reads the new value
                live_f = (rf | live_f) - wf
                live_b = (rb | live_b) - wb
        resid.reverse()
        lo, hi = 3, transactions - 3  # the steady-state middle band, free of warm-up/drain edge effects
        cursor = 0
        for k, steps in enumerate(per_txn):
            for _ in steps:
                pc, residf, residb = resid[cursor]
                cursor += 1
                if lo <= k < hi:
                    for reg in residf:
                        wide.setdefault(reg, set()).add(pc)
                    for reg in residb:
                        boolean.setdefault(reg, set()).add(pc)
        return wide, boolean

    cases: list[tuple[str, Lir, list[tuple[float, ...]]]] = [
        ("Delay", build_lir(_run(Delay().__call__), "Delay"), [(0.5,), (-0.5,), (1.5,), (2.0,)]),
        (
            "MBWide",
            build_lir(_run(MBWide().__call__), "MBWide"),
            [(1.0, 2.0), (-1.0, 2.0), (1.5, 3.0), (-2.0, 4.0)],
        ),
        ("BoolHold", build_lir(_run(BoolHold().__call__), "BoolHold"), [(1.0,), (-2.0,), (-0.5,), (2.0,)]),
        ("BoolLatch", build_lir(_run(BoolLatch().__call__), "BoolLatch"), [(True,), (False,), (True,), (True,)]),
        ("Swap", build_lir(_run(Swap().__call__), "Swap"), [(0.5,), (1.5,)]),
        ("Chain", build_lir(_run(Chain().__call__), "Chain"), [(0.5,), (1.5,), (2.5,)]),
        ("Overwrite", build_lir(_run(Overwrite().__call__), "Overwrite"), [(0.5,), (1.5,), (2.5,)]),
        (
            "Conditional",
            build_lir(_run(Conditional().__call__), "Conditional"),
            [(1.0, 2.0), (-1.0, 2.0), (1.5, 4.0), (-2.0, 1.0)],
        ),
        ("Early", build_lir(_run(Early().__call__), "Early"), [(0.5,), (1.5,)]),
        (
            "BoolToggle",
            build_lir(_run(BoolToggle().__call__), "BoolToggle"),
            [(0.5,), (1.5,), (-0.5,), (2.0,)],
        ),
        ("BoolSpin", build_lir(_run(BoolSpin().__call__), "BoolSpin"), [(0.5,), (1.5,), (-0.5,), (2.0,)]),
    ]
    compared = 0
    for name, lir, vectors in cases:
        last = lir.last_pc
        model_wide, model_bool = model_slot_residence(lir, vectors)
        # Restrict the comparison to the slot registers (scratch registers on a not-taken branch arm would be tinted by
        # the static all-paths tint but absent from a single steady run -- path coverage, not a defect). The vectors
        # take every arm, so a slot's carry into the next transaction is exercised on every path.
        for slot in lir.wide_state_slots:
            tint = {pc for pc in residence(lir).get(slot.reg, set()) if pc <= last}
            model = {pc for pc in model_wide.get(slot.reg.index, set()) if 1 <= pc <= last}
            assert tint == model, f"{name}: wide slot {slot.name} tint {sorted(tint)} != model {sorted(model)}"
            compared += 1
        for bslot in lir.bool_state_slots:
            tint = {pc for pc in residence(lir).get(bslot.reg, set()) if pc <= last}
            model = {pc for pc in model_bool.get(bslot.reg.index, set()) if 1 <= pc <= last}
            assert tint == model, f"{name}: bool slot {bslot.name} tint {sorted(tint)} != model {sorted(model)}"
            compared += 1
    assert compared >= 14, f"expected every kernel to contribute its slots, compared only {compared}"


def _respilling_kernel(x: float, y: float, a: bool, b: bool) -> float:
    t = x * y
    if a:
        if b:
            r = t / x
        else:
            r = t / y
    else:
        r = t * 3.0
    return r


def test_a_result_respills_past_a_one_step_branching_block() -> None:
    # The entry's product spills past its shrunk terminator into both arms, and the `a` arm is an empty branch on a
    # resident condition, one PC long, so the landing re-spills past its terminator into both of its own arms: the
    # landing recursion must re-key at every terminator it crosses, exactly as the model does.
    fmt = FloatFormat(6, 18)
    lir = build_lir(_run(_respilling_kernel, default_mir(fmt)), "respill")
    entry = lir.blocks[0]
    (fmul,) = [op for op in entry.ops if op.inst.operator.name == "fmul"]
    assert len(lir.write_landing_pcs(entry, fmul)) == 3
    model, interpreter = build_model_and_interpreter(_respilling_kernel, default_mir(fmt), "respill", fmt)
    for a in (False, True):
        for b in (False, True):
            for x, y in ((1.5, 2.5), (-3.0, 0.25)):
                vector = [fmt.encode(x), fmt.encode(y), a, b]
                assert model.run(*vector) == interpreter.run(*vector), (x, y, a, b)


def test_phi_install_does_not_clobber_the_branch_condition() -> None:
    # Regression (review): a phi-arm install physically writes the phi's register at the predecessor's tail, one step
    # BEFORE the branch terminator reads its condition at the boundary. The interference model used to define the phi
    # only at the merge head, so when an arm came from a branching block the phi could share the very register holding
    # that block's branch condition -- the install then overwrote the condition and the branch took the wrong arm
    # (model and RTL agreed with each other, so only a semantics check catches it). The CFG is built directly, so the
    # branching block's phi arm and its own condition are the only values in play.
    builder = MirBuilder(FMT, default_ifmt(FMT))
    entry = builder.block()
    then = builder.block()
    merge = builder.block()
    builder.position_at(entry)
    flag = builder.input("flag", BoolType())
    other = builder.input("other", BoolType())
    builder.branch(flag, then, merge)
    builder.position_at(then)
    inverted = builder.operation(BoolAndPrimitive(), [other, other], [BoolInversion(True), BoolInversion(True)])
    builder.jump(merge)
    builder.position_at(merge)
    merged = builder.phi(BoolType(), [(entry, other, BoolInversion()), (then, inverted, BoolInversion())])
    builder.output("out", merged, BoolInversion())
    builder.ret()
    model = build_model(build_lir(builder.finish(), "phi_cond_clobber"))
    for flag_value in (False, True):
        for other_value in (False, True):
            want = (not other_value) if flag_value else other_value
            assert model.run(flag_value, other_value)[0] is want, f"flag={flag_value} other={other_value}"


def test_state_writeback_installs_early_and_is_first_class() -> None:
    class LeakyDelay:
        def __init__(self) -> None:
            self._p = 0.0

        def __call__(self, x: float) -> float:
            out = self._p + x  # reads the old _p; the fadd result is the only output
            self._p = x  # a non-coalesced writeback whose source (the input x) is an ordinary register
            return out

    lir = build_lir(_run(LeakyDelay().__call__), "leaky_delay")
    (slot,) = lir.wide_state_slots
    # Nothing reads _p's register after the old live-in and its source is an ordinary register, so the copy installs
    # before the boundary -- freeing the source register for the rest of the transaction rather than pinning it there.
    block, copy = early_install(lir, slot)
    assert isinstance(copy.source.source, RegRef)
    assert lir.block_base[block.index] + copy.fire_step(lir.fetch_lag) < lir.last_pc
    # The writeback is a first-class event in the liveness model: the slot register holds a live value from the cycle
    # the new value LANDS (one PC after the copy fires and samples its source, `install_landing`).
    landing = lir.block_base[block.index] + copy.landing(lir.fetch_lag)
    assert landing in residence(lir)[slot.reg]
    # The next transaction reads the carried live-out, so the slot register stays live from its landing through the
    # boundary -- an early install is not the value's death.
    assert set(range(landing, lir.last_pc + 1)) <= residence(lir)[slot.reg]


def test_cfg_phi_merge_register_shows_residence() -> None:
    # A diamond merging two CONSTANT arms: constants are not register-backed, so neither coalesces -- the merged
    # register is written ONLY by the per-arm phi copies and read at the boundary, never by an operator. Without
    # phi-copy residence in the liveness, such a register would have a use but no def and collapse to an empty
    # (untinted) live set.
    def f(x: float, d: float) -> tuple[float, float]:
        if x > 0.0:
            z = 1.0
            w = x / d
        else:
            z = 2.0
            w = 0.0
        return z, w

    lir = build_lir(_run(f), "diamond")
    assert any(block.copies for block in lir.blocks), "the merge must be resolved by phi-arm copies"
    out = lir.outputs[0]
    assert isinstance(out.tap.source, RegRef)
    assert residence(lir).get(out.tap.source), "the phi-merged output register must be tinted live in the report"


def test_cfg_sign_folded_state_slot_is_reserved() -> None:
    # The folded sign on the live-out (`self.acc = -t`) keeps it from coalescing in place, so the slot register is
    # reserved for its live-in and installed by the boundary copy: no temporary may take it, even once the live-in's
    # last read has passed. (Without the sign fold the live-out would coalesce onto the slot register; see the next
    # test.)
    class SignFoldedBranch:
        def __init__(self) -> None:
            self.acc = 0.0

        def __call__(self, x: float) -> float:
            previous = self.acc
            if x > 0.0:
                t = x * 2.0
            else:
                t = x * 3.0
            self.acc = -t
            return self.acc + previous

    lir = build_lir(_run(SignFoldedBranch().__call__), "sign_folded")
    (slot,) = lir.wide_state_slots
    assert slot.name == "acc" and not isinstance(slot.install, InPlace)
    assert slot.reg.index not in {write.dst.index for block in lir.blocks for op in block.ops for write in op.writes}


def test_cfg_state_slot_coalesces_onto_its_register() -> None:
    # A state live-out that is an operator result landing after the live-in is fully read coalesces onto the slot
    # register: the producing operator writes it directly, so the slot needs no install copy.
    class Filt:
        def __init__(self) -> None:
            self.state = 0.0

        def __call__(self, x: float) -> float:
            self.state = self.state * 0.875 + x
            return float(x > 0.0) * self.state

    lir = build_lir(_run(Filt().__call__), "filt")
    assert any(block.inline_ops for block in lir.blocks)
    (slot,) = lir.wide_state_slots
    assert isinstance(slot.install, InPlace), "the slot live-out must coalesce onto the slot register (no install copy)"
    model = build_model(lir)
    model.reset()
    # The coalesced state carries over: 0*0.875 + 2 = 2, then 2*0.875 + 1 = 2.75, both exact.
    assert [float(model.run(x)[0]) for x in (2.0, 1.0)] == [2.0, 2.75]


def test_cfg_branch_conditions_reuse_boolean_registers() -> None:
    # Sequential data-dependent branches: each condition is computed, tested at its boundary, and dead before the next,
    # so the boolean bank reuses one register across them instead of allocating one per branch.
    def f(x: float, y: float, z: float) -> float:
        a = x
        if x > 0.0:
            a = a + 1.0
        if y > 0.0:
            a = a + 2.0
        if z > 0.0:
            a = a + 4.0
        return a

    result = synthesize(f, replace(_FROZEN_OPTIONS, ifconv_max_ops=0), name="branches")
    verilog = result.verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    relations = [tap for firing in issues(verilog) for tap in firing if any(r in tap for r in _RELATIONS)]
    assert len(relations) == 3
    _, boolean = register_counts(verilog)
    assert boolean == 1
    model = result.numerical_model.elaborate()
    for vector in itertools.product((-1.0, 1.0), repeat=3):
        assert float(model.run(*vector)[0]) == f(*vector), vector


def test_diamond_op_result_arms_coalesce() -> None:
    # A forced float diamond merges two op-result arms in mutually exclusive blocks; with no interference they coalesce
    # onto the merged register, so the phi installs NO copy at all (and certainly no no-op self-copy). The result stays
    # correct on both arms -- bit-exact value preservation against the RTL is the cosim's job; here we pin the win.
    def f(x: float, y: float) -> float:
        if x > 0.0:
            z = x + y
        else:
            z = x * y
        return z * x  # an operator use of the merged value, not only the boundary output

    result = synthesize(f, replace(OPTIONS, ifconv_max_ops=0), name="phicoal")
    # The kernel has no inline operation, so a landing could only be a phi copy.
    assert landings(result.verilog_output.verilog) == [], "the diamond's op-result arms must coalesce away their copies"
    model = result.numerical_model.elaborate()
    for a, b in ((2.0, 3.0), (-2.0, 3.0), (1.5, -4.0)):
        ref = (a + b) * a if a > 0.0 else (a * b) * a
        got = float(model.run(a, b)[0])
        assert got == ref, f"{a},{b}: {got} vs {ref}"


def test_loop_carried_phi_coalesces_only_when_non_interfering() -> None:
    # A directed loop whose carried value is read once (read-first) before its update lands: the header phi and its
    # back-edge arm (an op result) do not interfere, so they coalesce -- the loop body installs no register-source copy.
    # Only the entry constants (acc=0, i=0) keep their copies. (The public value twin is
    # test_public_api_behavior.py test_pure_loop_carried_recurrence_matches_reference.)
    def f(x: float, n: float) -> float:
        acc = 0.0
        i = 0.0
        while i < n:  # a trip count the compiler cannot see keeps the loop
            acc = acc + x
            i = i + 1.0
        return acc

    lir = build_lir(_run(f), "accum")
    assert any(
        isinstance(block.terminator, Jump)
        and isinstance(block.terminator.target, int)
        and lir.block_base[block.terminator.target] <= lir.block_base[block.index]
        for block in lir.blocks
    ), "the premise of this test: a back edge"
    register_source_copies = [
        copy for block in lir.blocks for copy in block.copies if isinstance(copy.source.source, RegRef)
    ]
    assert not register_source_copies, "the non-interfering back-edge arms must coalesce (no register-source copy)"

    # The dual: Newton's reciprocal carries a value read several times across the body, so the header phi overlaps the
    # back-edge update (the new value lands while the old is still needed). The oracle must refuse that merge -- the
    # back-edge arm (an operator result) stays installed by a copy at the loop body's tail.
    from recip_newton import NewtonReciprocal  # noqa: PLC0415  (example kernels live under examples/)

    recip = build_lir(_run(NewtonReciprocal().__call__), "recip")
    back_edge_op_copies = [
        copy
        for block in recip.blocks
        if isinstance(block.terminator, Jump)
        and isinstance(block.terminator.target, int)
        and recip.block_base[block.terminator.target] <= recip.block_base[block.index]
        for copy in block.copies
        if isinstance(copy.source.source, RegRef)
    ]
    assert back_edge_op_copies, "the interfering loop-carried Newton update must keep its back-edge install copy"


def test_state_early_copy_frees_source_register() -> None:
    # The trapezoidal integrator's update is `_x_prev = in_x`. in_x's only late use is feeding that writeback, so the
    # copy installs in_x into the _x_prev slot register early; in_x's register is then reused by a later operation
    # instead of being pinned to the boundary -- the register-efficiency win this enables.
    from trapezoidal_leaky_streaming_integrator import TrapezoidalLeakyStreamingIntegrator

    lir = build_lir(_run(TrapezoidalLeakyStreamingIntegrator(k=2**-22).__call__), "trapz")
    (xprev,) = [s for s in lir.wide_state_slots if s.name == "_x_prev"]
    (in_x,) = [load for load in lir.wide_inputs if load.name == "x"]
    block, copy = early_install(lir, xprev)
    assert in_x.dst == copy.source.source
    assert copy.issue_cycle == 0
    reuses = [
        landing_cycle(op.commit_cycle, lir.fetch_lag)
        for op in block.ops
        for write in op.writes
        if write.dst == in_x.dst
    ]
    assert reuses and min(reuses) > copy.fire_step(lir.fetch_lag), "the register is reused only once the copy read it"


def test_sign_paired_constants_collapse_to_one_magnitude() -> None:
    # +c and -c share a single nonnegative pool entry; the sign rides the (free) per-operand sign control. Addends,
    # because the optimizer peels a multiplier's sign into a negation over the product and leaves an addend's alone.
    def f(a: float, b: float) -> tuple[float, float]:
        return a + 1000.0, b + (-1000.0)

    lir = build_lir(_run(f), "f")
    assert lir.wide_consts == [FMT.encode(1000.0)]
    operands = [
        opnd
        for block in lir.blocks
        for op in block.ops
        for opnd in op.operands
        if isinstance(opnd.source, WideConstRef)
    ]
    assert [opnd.source.index for opnd in operands] == [0, 0]
    assert {opnd.conditioner for opnd in operands} == {FloatSignControl.IDENTITY, FloatSignControl.NEGATE}
    assert [float(value) for value in build_model(lir).run(1.0, 2.0)] == [1001.0, -998.0]


def test_constant_pool_is_canonically_nonnegative() -> None:
    import ekf1_stateful
    import numpy as np

    filt = ekf1_stateful.Ekf1(
        x=[0.1e-3, 0.0, 0.0],
        P_urt=[1e3, 0.0, 0.0, 1e6, 0.0, 1e-3],
        R_diag=[1e3, 1e-6],
        Q_diag=np.array([1e-3, 1e9, 1e-9]),
    )
    lir = build_lir(_run(filt.update), "ekf1_stateful")
    # Only floats fold their sign into the port conditioner; an integer constant (the scaler's exponent) is stored
    # as written.
    floats = [c for c in lir.wide_consts if isinstance(c, FloatValue)]
    assert all(not c.negative for c in floats)
    assert len(floats) == 6  # the ±1000.0 pair collapsed to one magnitude
    assert len(lir.wide_consts) == 7  # plus the scaler's integer exponent


def test_stateful_slot_register_gaps_are_reused() -> None:
    # A coalesced state slot's register, dead through the middle of the frame, is reused for temporaries instead of
    # being reserved.
    import ekf1_stateful
    import numpy as np

    filt = ekf1_stateful.Ekf1(
        x=[0.1e-3, 0.0, 0.0],
        P_urt=[1e3, 0.0, 0.0, 1e6, 0.0, 1e-3],
        R_diag=[1e3, 1e-6],
        Q_diag=np.array([1e-3, 1e9, 1e-9]),
    )
    result = synthesize(filt.update, _FROZEN_OPTIONS, name="ekf1_stateful")
    # Gap reuse sheds the fully-reserved 53 down to the count the frozen tuning settles on (the allocator trades
    # registers for mux arms at the configured price, so the count is a property of the tuning).
    wide, _ = register_counts(result.verilog_output.verilog)
    assert wide == 47


def test_mirrors_mark_only_the_symmetric_taps() -> None:
    # The allocator's orientation move below swaps an orientable firing's operands, which is only sound if every tapped
    # result has a mirror answering it bit-exactly under the exchange. This pins the metadata; the bit-exact symmetry
    # itself is pinned publicly by test_arithmetic_behavior.py's commuted-edge sweeps.
    adder = FAddPrimitive(FAddOperator.build(FMT, lean.fadd()))
    multiplier = FMulPrimitive(FMulOperator.build(FMT, lean.fmul(), lean.WMULTIPLIER))
    assert adder.mirrored == adder and multiplier.mirrored == multiplier
    assert FDivPrimitive(FDivsqrtOperator.build(FMT, lean.fdivsqrt())).mirrored is None
    comparator = FCmpOperator.build(FMT, lean.fcmp())
    gt, eq, lt = (FCmpPrimitive.of(comparator, relation)[0] for relation in (Relation.GT, Relation.EQ, Relation.LT))
    assert flipped({"gt": gt, "eq": eq, "lt": lt}) == {"gt": lt, "eq": eq, "lt": gt}
    assert flipped({"gt": gt, "min": FMinPrimitive(comparator)}) is None


def test_orientation_reclaims_multiplier_reach() -> None:
    # `a * b + c * a`: read in source order the multiplier's first port takes {a, c} and its second {b, a}, two
    # arms; with the second product read the other way round the first port takes a alone and the second {b, c},
    # one arm. The allocator owns the orientation, so the build lands at one.
    def f(a: float, b: float, c: float) -> float:
        return a * b + c * a

    lir = build_lir(_run(f), "oriented_products", FROZEN_TUNING)
    products = [op for block in lir.blocks for op in block.ops if op.inst.operator.name == "fmul"]
    assert len(products) == 2, "the premise needs both products to survive HIR as multiplies"
    books = read_sources_per_port(lir)
    assert sum(max(0, len(book) - 1) for (inst, _), book in books.items() if inst.operator.name == "fmul") == 1


def test_bool_to_float_cast_result_is_live_on_its_landing_cycle() -> None:
    # Regression: a bool->float cast is an inline combinational op written into the array directly, so its WIDE result
    # lands at landing_cycle(commit) = commit + fetch_lag + READ_FIRST_EDGE -- the combinational landing. Landing it any
    # later marks it past its true landing (and, for a boundary cast, past the initiation interval, so its report cell
    # falls off the grid) and leaves a consumer's read cycle outside its residence. Here a multiply consumes the cast
    # result.
    def f(x: float) -> float:
        return float(x > 0.0) * x

    lir = build_lir(_run(f), "cast_mul")
    interval = lir.last_pc
    casts = [(b, op) for b in lir.blocks for op in b.inline_ops if isinstance(op.write.dst, RegRef)]
    assert casts, "expected a bool->float cast result in the wide bank"
    for block, op in casts:
        base = lir.block_base[block.index]
        landing = base + landing_cycle(op.commit_cycle, lir.fetch_lag)
        assert 1 <= landing <= interval  # within the rendered schedule grid, not one row past the boundary
        # The cast write lands at its combinational landing: write_landing_pcs places every result via landing_cycle.
        # Landing it one cycle later would return base + commit + 4 here -- this is the discriminating guard, since
        # the liveness alone is a union over the register's reuse and stays satisfied even with the late landing.
        assert lir.write_landing_pcs(block, op) == [landing]
        assert landing in residence(lir)[op.write.dst]
    cast_regs = {op.write.dst for _, op in casts}
    # The consuming multiply must read the cast result within its residence (no late-def gap).
    for fblock in lir.blocks:
        for fop, operand in ((fop, operand) for fop in fblock.ops for operand in fop.operands):
            if operand.source in cast_regs:
                read = read_cycle(lir.block_base[fblock.index] + fop.issue_cycle, lir.fetch_lag)
                assert isinstance(operand.source, RegRef)
                assert read in residence(lir)[operand.source]


def test_two_relations_over_one_operand_pair_fuse_into_one_firing() -> None:
    # Two DIFFERENT relations over the same operand pair tap two distinct output ports of one comparator activation,
    # so they fuse into a single firing: one instance issue, one operand read, two boolean writes -- the multi-output
    # machinery exercised end to end on the boolean side. The model must still produce both values correctly, which
    # also holds the two simultaneous landings to distinct registers.
    def f(a: float, b: float) -> tuple[float, ...]:
        below = a < b
        same = a == b
        return float(below), float(same)

    result = synthesize(f, OPTIONS, name="fused_relations")
    verilog = result.verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    (firing,) = issues(verilog)
    assert len(firing) == 2, "lt and eq taps of one operand pair must fuse into one comparator firing"
    model = result.numerical_model.elaborate()
    for a, b in [(1.0, 2.0), (2.0, 1.0), (1.5, 1.5)]:
        below, same = (float(v) for v in model.run(a, b))
        assert below == float(a < b) and same == float(a == b), f"a={a} b={b}"


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_commutative_comparator_swap_permutes_output_taps(config: OperatorCase) -> None:
    # The comparator is commutative under the gt/lt flag exchange. Two mirrored comparisons over one operand pair in
    # two blocks (one block's would ride one firing) otherwise read (a,b) and (b,a) -- two registers per read port; the
    # port assignment orients one of them swapped, shrinking each port's read-set to a single register, and the swapped
    # firing's lt tap moves to gt. Bit-exact because the ZKF ordering is total and compare is antisymmetric.
    def f(a: float, b: float, c: float) -> float:
        if a < b:
            y = a / c
        else:
            y = c
        return y + float(b < a)

    lir = build_lir(_run(f, config.make_mir(FMT)), f"mirrored_{config.label}")
    firings = [op for block in lir.blocks for op in block.ops if op.inst.operator.name == "fcmp"]
    assert len(firings) == 2
    sources = [tuple(operand.source for operand in op.operands) for op in firings]
    assert sources[0] == sources[1], "the allocator must orient both firings to read the same registers per port"
    ports = sorted(primitive.output_name for op in firings for primitive, _ in op.taps)
    assert ports == ["a_gt_b", "a_lt_b"], "exactly one firing's lt tap must move to gt under the swap"
    # The public value twin is test_public_api_behavior.py test_commuted_comparisons_agree_bool_exact.


@pytest.mark.parametrize("config", PIPELINE_OP_CASES, ids=lambda config: config.label)
def test_chained_slot_live_in_blocks_early_install(config: OperatorCase) -> None:
    # Regression (review): a slot whose live-in feeds ANOTHER slot's live-out ("self._a = self._b") was documented as
    # unable to early-install, but only the coalescing test consulted that fact -- the early-install decision did not,
    # so "_b"'s new value landed before "_a"'s boundary copy captured the old one. The RTL then returned the NEW "_b"
    # through "_a" while the model kept the old one (cosim diverged on the second transaction). The tapped slot must
    # install at the boundary, and the model must match plain Python.
    lir = build_lir(_run(ChainedSlots().__call__, config.make_mir(FMT)), f"chained_slots_{config.label}")
    slots = {slot.name: slot for slot in lir.wide_state_slots}
    assert isinstance(slots["_b"].install, Boundary), "the tapped slot must not install early"
    reference = ChainedSlots()
    model = build_model(lir)
    for x in (2.0, 3.0, 4.0):
        got = float(model.run(x)[0])
        want = reference(x)
        assert abs(got - want) <= 1e-2 * max(1.0, abs(want)), f"x={x}: {got} vs {want}"


def test_select_folds_arm_signs_into_operand_conditioners() -> None:
    # `x if c else -x` costs exactly one comparison and one select: the arm negation rides the select's operand
    # conditioner (the inline dual of the operators' sign sidebands), never a separate float operation.
    def f(x: float, c: float) -> float:
        y = x if c > 0.0 else -x
        return y

    verilog = synthesize(f, OPTIONS, name="signed_select").verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1 and len(issues(verilog)) == 1
    (select,) = landings(verilog)  # a diamond left unconverted would land phi copies instead of one select
    _, arms = select.split("?")
    arm_true, arm_false = arms.split(":")
    assert not arm_true.startswith("-") and arm_false.startswith("-"), select
    # The public value twin is test_public_api_behavior.py test_sign_folds_into_select_both_orientations.


@pytest.mark.parametrize("config", COMPARATOR_OP_CASES, ids=lambda config: config.label)
def test_state_early_install_respects_a_select_reader(config: OperatorCase) -> None:
    # Pins the read-step frame of the state early-install bound: an inline select reads its operands at its fire
    # step (issue + latency + fetch_lag + 1), one cycle past where an issue-frame bound would have allowed the
    # slot's install copy to fire -- an early install bounded by issue cycles would overwrite the live-in before
    # the select reads it (RTL would take the NEW value through `old` while the model keeps the old one).
    lir = build_lir(_run(SelectHold().step, config.make_mir(FMT)), f"select_hold_{config.label}")
    selects = [
        (block, op)
        for block in lir.blocks
        for op in block.inline_ops
        if isinstance(op.primitive, SelectPrimitive) and op.primitive.scalar_type.is_wide
    ]
    assert len(selects) == 1
    ((block, select),) = selects
    (slot,) = lir.wide_state_slots
    select_read_pc = lir.block_base[block.index] + read_cycle(select.issue_cycle, lir.fetch_lag)
    assert isinstance(slot.install, Early), "the premise needs an early install"
    early_block, copy = early_install(lir, slot)
    fire = lir.block_base[early_block.index] + copy.fire_step(lir.fetch_lag)
    assert fire >= select_read_pc, "the install must not precede the select's read"
    reference = SelectHold()
    model = build_model(lir)
    for x, c in [(2.0, 1.0), (3.0, -1.0), (4.0, 1.0), (5.0, -1.0)]:
        got = float(model.run(x, c)[0])
        want = reference.step(x, c)
        assert abs(got - want) <= 1e-2 * max(1.0, abs(want)), f"x={x} c={c}: {got} vs {want}"


def test_an_input_latched_by_a_working_ret_block_installs_on_its_first_cycle() -> None:
    lir = build_lir(_run(InputLatchSelect().__call__), "input_latch_select")
    (slot,) = lir.wide_state_slots
    assert early_install(lir, slot)[1].issue_cycle == 0
    assert lir.wide_register_count == 2, "the input's register must be free for the select's result"
    reference = InputLatchSelect()
    model = build_model(lir)
    for x, b in [(2.5, True), (-1.0, False), (4.0, True), (0.5, True), (3.0, False), (6.0, True)]:
        assert float(model.run(x, b)[0]) == reference(x, b)


def test_not_folds_into_every_sink_position() -> None:
    # A semantic NOT never materializes hardware: it becomes a free inversion conditioner at each consumer. The
    # kernel routes one comparison's negation into a logic operand, a bool output, and a bool->float cast, and reads
    # the comparison plain too, so the flag lands as computed; nothing may land beyond the band and the casts, and the
    # inversions must ride the operand sidebands.
    def f(a: float, b: float, c: float) -> tuple[float, ...]:
        above = a > b
        flag = not above
        out_logic = flag and (c > 0.0)
        return float(flag), float(out_logic), float(above)

    landed = landings(synthesize(f, OPTIONS, name="not_sinks").verilog_output.verilog)
    assert len(landed) == 4 and sum("=float(" in landing for landing in landed) == 3, landed
    (band,) = [landing for landing in landed if ")&(" in landing]
    assert "=(~" in band, band
    # The public value twins are test_public_api_behavior.py's per-position NOT tests (logic operand, bool output).


def test_not_on_a_branch_condition_swaps_the_targets() -> None:
    # `if not cond` costs nothing: the branch takes the complementary target instead of inverting the register.
    # The division arms keep the diamond a real branch (if-conversion refuses them).
    def f(a: float, b: float) -> float:
        if not (a > b):
            y = a / (b * b + 1.0)
        else:
            y = b / (a * a + 1.0)
        return y

    verilog = synthesize(f, OPTIONS, name="not_branch").verilog_output.verilog
    assert landings(verilog) == [], "the NOT must not materialize any gate"
    # The public value twin is test_public_api_behavior.py test_not_as_branch_condition.


def test_double_negation_cancels() -> None:
    def f(a: float, b: float) -> float:
        flag = not (not (a > b))
        return float(flag)

    (cast,) = landings(synthesize(f, OPTIONS, name="double_not").verilog_output.verilog)
    assert "=float(b" in cast, cast
    # The public value twin is test_public_api_behavior.py test_double_negation_is_identity.


def test_value_consumed_in_both_polarities_shares_one_producer() -> None:
    # `x` and `not x` share one comparator tap and one boolean register: the polarity lives on each consumer.
    def f(a: float, b: float) -> tuple[float, ...]:
        flag = a > b
        return float(flag), float(not flag)

    verilog = synthesize(f, OPTIONS, name="both_polarities").verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    assert [len(firing) for firing in issues(verilog)] == [1], "one tap serves both polarities"
    # The public value twin is test_public_api_behavior.py test_comparison_in_both_polarities.


@pytest.mark.parametrize("config", COMPARATOR_OPTIONS_CASES, ids=lambda config: config.label)
def test_inverted_bool_phi_arm_installs_with_opposite_polarities(config: OptionsCase) -> None:
    # The headline NOT-folding generalization end to end: a bool phi whose two arms reference the SAME base value under
    # opposite inversions (one arm rewrites the flag as its own negation). The two install copies must carry
    # opposite-polarity sources, and the model must take the correct value on both paths. The division keeps the
    # diamond a real branch (bool-phi diamonds are refused by if-conversion anyway; the div makes it doubly so).
    def f(a: float, b: float, c: float) -> tuple[float, ...]:
        flag = a > b
        if c > 0.0:
            flag = not flag
            d = a / (c * c + 1.0)
        else:
            d = b
        return float(flag), d

    verilog = synthesize(f, config.make_options(FMT), name=f"inverted_arm_{config.label}").verilog_output.verilog
    # The kernel has no inline boolean operation, so every boolean landing is an install copy.
    copies = [landing for landing in landings(verilog) if landing.startswith("b")]
    assert len(copies) == 2, copies
    assert len({copy.replace("~", "") for copy in copies}) == 1, "both arms read the same base flag register"
    assert sum("~" in copy for copy in copies) == 1, "the arms carry opposite polarities"
    # The public value twin is test_public_api_behavior.py test_not_in_boolean_phi_arm.


def test_boolean_registers_are_reused_within_a_block() -> None:
    # Exact per-consumer read steps free a condition's register once its last reader fires, so a chain of sequential
    # selects whose conditions die mid-block shares a few boolean registers instead of one per condition. The chain
    # is data-dependent (each select feeds the next comparison), so the conditions' lifetimes are disjoint.
    def f(x: float) -> float:
        for _ in range(6):
            x = (x - 1.0) if x > 1.0 else (x + 1.0)
        return x

    result = synthesize(f, _FROZEN_OPTIONS, name="breg_reuse")
    verilog = result.verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    conditions = len([tap for firing in issues(verilog) for tap in firing if any(r in tap for r in _RELATIONS)])
    assert conditions == 6, "the unrolled chain carries six comparisons"
    _, boolean = register_counts(verilog)
    assert boolean == 1, "disjoint condition lifetimes must share one register"
    model = result.numerical_model.elaborate()
    for x in (0.0, 3.5, -2.0):
        assert float(model.run(x)[0]) == f(x), x


def test_boolean_logic_chain_reuses_registers_on_the_tight_same_bank_edge() -> None:
    # The band/bor same-bank reuse path (distinct from the select-cond reader exercised above): a deep boolean
    # reduction over many comparisons produces intermediate flags that die as the next gate consumes them, on the
    # tightest read-first edge (an inline gate reads its operand on exactly the step the next result's write-enable
    # fires; landing = fire + 1 keeps R(a) < W(b)). The chain must collapse onto a handful of registers.
    def f(a: float, b: float, c: float, d: float, e: float, g: float) -> float:
        return 1.0 if (a > b and c > d and e > g and a > d and b > e) else 0.0

    verilog = synthesize(f, _FROZEN_OPTIONS, name="bool_chain").verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    comparisons = len([tap for firing in issues(verilog) for tap in firing if any(r in tap for r in _RELATIONS)])
    ands = sum(")&(" in landing for landing in landings(verilog))
    assert (comparisons, ands) == (5, 4)
    _, boolean = register_counts(verilog)
    assert boolean == 2, "the chained flags must reuse registers"
    # The public value twin for the tight same-bank edge is test_overlap_behavior.py
    # test_cross_bank_chain_edges_match_reference.


def test_a_branch_ends_the_transaction_on_either_arm_through_blocks_without_pcs() -> None:
    shapes = {
        name: (mir := _run(kernel), build_lir(mir, name))
        for name, kernel in [("else", else_exit), ("then", then_exit), ("nested", nested_exit)]
    }
    for name, (mir, lir) in shapes.items():
        assert mir.ret_block not in lir.block_base, f"{name}: the Ret block does no work and takes no PC"
        assert len(lir.exit_pcs) == {"else": 2, "then": 2, "nested": 3}[name], f"{name}: one exit PC per path"
    entry = {name: lir.blocks[0] for name, (_, lir) in shapes.items()}
    assert isinstance(entry["else"].terminator, Branch) and entry["else"].terminator.if_false == Exit()
    assert isinstance(entry["then"].terminator, Branch) and entry["then"].terminator.if_true == Exit()
    nested_mir, nested_lir = shapes["nested"]
    assert len(nested_mir.blocks) - len(nested_lir.blocks) == 2, "a chain of blocks without work is resolved through"


class _AliasedFloatState:
    """Two float attributes assigned one CSE'd value each transaction and never read: a public one and its alias."""

    def __init__(self) -> None:
        self.pub = 0.0
        self._alias = 0.0

    def step(self, a: float, b: float) -> float:
        self.pub = a + b
        self._alias = a + b
        return self.pub


def test_unread_public_state_keeps_only_its_port() -> None:
    # Regression (user): a public state slot nothing reads keeps only its port, so PFD's `up` and `down` cost no
    # register and no copy beside `_ref_pending` and `_fb_pending`; a float attribute and its alias, neither read, keep
    # no register at all.
    from phase_frequency_detector import PhaseFrequencyDetector  # noqa: PLC0415

    pfd = build_lir(_run(PhaseFrequencyDetector().__call__), "pfd_ports", FROZEN_TUNING)
    assert pfd.bool_register_count == 5
    assert pfd.wide_register_count == 0  # purely boolean: the wide bank is unused
    assert len(pfd.bool_state_slots) == 2  # `up` and `down` keep no slot
    assert all(isinstance(slot.install, InPlace) for slot in pfd.bool_state_slots)

    flt = build_lir(_run(_AliasedFloatState().step), "aliased_float")
    assert not flt.wide_state_slots


_CORDIC_OPTIONS = default_options(FMT)

_CORDIC_RESULTS = ("sin(", "cos(", "atan2(", "hypot(")


def _instance_counts(lir: Lir) -> Counter[str]:
    return Counter(inst.operator.name for inst in lir.instances)


def _firings(lir: Lir, mnemonic: str) -> list[PooledScheduledOp]:
    return [op for block in lir.blocks for op in block.ops if op.inst.operator.name == mnemonic]


def _multiplier_options(instances: int) -> Options:
    return Options(
        operator=OperatorOptions(fadd=lean.fadd(), fmul=lean.fmul(instances=instances), fcmp=lean.fcmp()),
        ffmt=FMT,
        wmultiplier=18,
    )


def _four_products(a: float, b: float, c: float, d: float) -> tuple[float, float, float, float]:
    return a * b, b * c, c * d, d * a


def test_a_second_multiplier_shortens_an_independent_product_chain() -> None:
    one = synthesize(_four_products, _multiplier_options(1), name="products_one")
    two = synthesize(_four_products, _multiplier_options(2), name="products_two")
    assert instance_count(one.verilog_output.verilog, "fmul") == 1
    assert instance_count(two.verilog_output.verilog, "fmul") == 2
    assert len(issues(two.verilog_output.verilog)) == len(issues(one.verilog_output.verilog)) == 4
    assert (one.latency[0], two.latency[0]) == (7, 5)


def test_a_dependent_product_chain_leaves_the_second_multiplier_uninstantiated() -> None:
    # The budget is a cap: nothing here can co-issue, so the second instance is configured and never built.
    def chain(a: float, b: float, c: float, d: float) -> float:
        return a * b * c * d

    verilog = synthesize(chain, _multiplier_options(2), name="products_chain").verilog_output.verilog
    assert instance_count(verilog, "fmul") == 1
    assert len(issues(verilog)) == 3


def _sums_awaited_unequally(x: int, y: int, z: int, w: int, v: int) -> tuple[int, int]:
    a = x + y
    b = z + w
    return b + v, a + b


def _sums_of_three(a: int, b: int, c: int, v: int) -> tuple[int, int, int]:
    p = a + 1
    q = b + 2
    r = c + 3
    return p + q, r + v, p + r


def _sums_of_three_written_otherwise(a: int, b: int, c: int, v: int) -> tuple[int, int, int]:
    q = b + 2
    r = c + 3
    p = a + 1
    return p + q, r + v, p + r


def _products_then_sums(a: int, b: int, c: int, d: int, e: int) -> tuple[int, int]:
    q = d * e
    p = a * b
    r = p + c
    s = p + q
    return r, s


@pytest.mark.parametrize(
    "kernel, latency",
    [
        (_sums_awaited_unequally, 9),
        (_sums_of_three, 10),
        (_sums_of_three_written_otherwise, 10),
        (_products_then_sums, 7),
    ],
)
def test_the_result_most_firings_wait_for_goes_first(kernel: Callable[..., tuple[int, ...]], latency: int) -> None:
    """Every firing here is as far from the end as its rivals; no statement order may cost the cycle others save."""
    operators = OperatorOptions(iadds=IAddsOptions(stage_input=1, stage_output=1), imuls=IMulsOptions())
    result = synthesize(kernel, Options(operator=operators, wmultiplier=18), name="contended")
    assert result.latency == (latency, latency)
    sim = result.numerical_model.elaborate()
    arguments = [3, -5, 7, 11, 13][: len(result.input_ports)]
    assert [int(value) for value in sim.run(*arguments)] == list(kernel(*arguments))


def _sums_ahead_of_nested_branches(a: int, b: int, c: int, d: int, e: int, j: int) -> tuple[int, int, int]:
    x0 = b * d
    g = a < b
    x1 = d - c
    x2 = e + x0
    x3 = d + j
    f = d < x3
    x4 = x1 + a
    x5 = x2 - x3
    if f:
        if g:
            y = a + 11
        else:
            y = b + 12
    else:
        y = c + 13
    return y, x4, x5


def test_an_order_that_costs_a_path_elsewhere_leaves_the_next_best_to_be_tried() -> None:
    """The order that ends the first block soonest delays what follows; another one ends it later and delays nothing."""
    operators = OperatorOptions(iadds=IAddsOptions(stage_input=1, stage_output=1), imuls=IMulsOptions())
    options = Options(operator=operators, wmultiplier=18, ifconv_max_ops=0)
    result = synthesize(_sums_ahead_of_nested_branches, options, name="next_best_order")
    assert result.latency[0] == 15
    sim = result.numerical_model.elaborate()
    for arguments in ((1, 2, 3, 4, 5, 6), (2, 1, 3, 4, 5, 6), (1, 2, 3, 4, 5, -6)):
        assert [int(value) for value in sim.run(*arguments)] == list(_sums_ahead_of_nested_branches(*arguments))


def test_relations_ride_the_sort_of_the_same_operands() -> None:
    """A min, a max and two relations over one pair, one relation reading it the other way round: one firing."""

    def kernel(a: float, b: float) -> tuple[float, float, bool, bool]:
        return min(a, -b), max(a, -b), a < -b, -b < a

    verilog = synthesize(kernel, _multiplier_options(1), name="sort_coalesce").verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    (firing,) = issues(verilog)
    assert len(firing) == 4


def test_a_relation_rides_the_sort_whatever_spells_its_sign_chain() -> None:
    """`abs(-a)` and `abs(a)` reach the comparator as one conditioned operand, so the two are one firing."""

    def kernel(a: float, b: float) -> tuple[float, bool]:
        return min(abs(-a), b), abs(a) < b

    verilog = synthesize(kernel, _multiplier_options(1), name="sort_sign_chain").verilog_output.verilog
    assert instance_count(verilog, "fcmp") == 1
    (firing,) = issues(verilog)
    assert len(firing) == 2


def test_hypot_fuses_with_atan2_regardless_of_operand_order() -> None:
    # hypot is commutative and sign-invariant, so hypot(x, y) must still fuse into atan2(y, x)'s CORDIC despite the
    # operand order; otherwise the idiomatic spelling silently spins up primitives.
    def kernel(y: float, x: float) -> tuple[float, float]:
        return math.hypot(x, y), math.atan2(y, x)

    verilog = synthesize(kernel, _CORDIC_OPTIONS, name="hypot_swapped_fuse").verilog_output.verilog
    assert instance_count(verilog, "fcordic") == 1 and instance_count(verilog, "fcmp") == 0
    (firing,) = [firing for firing in issues(verilog) if firing[0].startswith(_CORDIC_RESULTS)]
    assert len(firing) == 2


def test_lone_sin_is_one_firing_with_untapped_cos() -> None:
    def kernel(x: float) -> float:
        return math.sin(x)

    verilog = synthesize(kernel, _CORDIC_OPTIONS, name="lone_sin").verilog_output.verilog
    assert instance_count(verilog, "fcordic") == 1
    (firing,) = [firing for firing in issues(verilog) if firing[0].startswith(_CORDIC_RESULTS)]
    assert len(firing) == 1


def test_lone_hypot_decomposes_without_spinning_up_a_cordic() -> None:
    def kernel(y: float, x: float) -> float:
        return math.hypot(y, x)

    verilog = synthesize(kernel, _CORDIC_OPTIONS, name="lone_hypot").verilog_output.verilog
    assert instance_count(verilog, "fcordic") == 0  # no CORDIC is spun up for a hypotenuse that has no angle beside it
    # The exponent scaling needs no comparator and no division, and the root sees a sum of two squares taken at a scale
    # that cannot overflow.
    assert divsqrt_builds(verilog) == [1] and instance_count(verilog, "filog2") == 1
    assert instance_count(verilog, "fcmp") == 0
    # Both legs are extracted on the one instance and all three scalings ride one scaler.
    assert instance_count(verilog, "fmul_ilog2") == 1
    taps = [tap for firing in issues(verilog) for tap in firing]
    assert sum(tap.startswith("ilog2(") for tap in taps) == 2 and sum("×2^" in tap for tap in taps) == 3


def test_a_zero_leg_costs_a_magnitude_nothing() -> None:
    # Otherwise a scaler, a multiply, an add and a compare/select survive for a leg that is identically zero,
    # which `imu_fusion`'s coarse alignment writes literally.
    def four(a: float, b: float, c: float) -> float:
        return math.hypot(a, b, c, 0.0)

    def three(a: float, b: float, c: float) -> float:
        return math.hypot(a, b, c)

    padded = synthesize(four, _CORDIC_OPTIONS, name="zero_leg")
    bare = synthesize(three, _CORDIC_OPTIONS, name="no_zero_leg")
    assert instantiated_modules(padded) == instantiated_modules(bare)
    padded_verilog, bare_verilog = padded.verilog_output.verilog, bare.verilog_output.verilog
    for operator in ("filog2", "fmul_ilog2", "fmul", "fadd", "iadds"):
        assert instance_count(padded_verilog, operator) == instance_count(bare_verilog, operator), operator
    assert sorted(issues(padded_verilog)) == sorted(issues(bare_verilog))


def test_dropping_a_zero_leg_hands_the_pair_back_to_the_cordic() -> None:
    # A three-legged magnitude cannot ride the CORDIC's magnitude port, but once the constant leg goes the
    # survivors are a pair over the atan2's own operands.
    def kernel(y: float, x: float) -> tuple[float, float]:
        return math.hypot(y, x, 0.0), math.atan2(y, x)

    verilog = synthesize(kernel, _CORDIC_OPTIONS, name="zero_leg_fuse").verilog_output.verilog
    assert instance_count(verilog, "fcordic") == 1
    assert len([firing for firing in issues(verilog) if firing[0].startswith(_CORDIC_RESULTS)]) == 1
    assert instance_count(verilog, "filog2") == 0 and instance_count(verilog, "fdivsqrt") == 0


def test_a_two_legged_magnitude_still_fuses_with_an_adjacent_atan2() -> None:
    # The n-ary operator must not cost the pair its CORDIC.
    def kernel(y: float, x: float) -> tuple[float, float]:
        return math.hypot(y, x), math.atan2(y, x)

    verilog = synthesize(kernel, _CORDIC_OPTIONS, name="narity_pair_fuse").verilog_output.verilog
    assert instance_count(verilog, "fcordic") == 1
    assert len([firing for firing in issues(verilog) if firing[0].startswith(_CORDIC_RESULTS)]) == 1
    assert instance_count(verilog, "filog2") == 0


def test_independent_sincos_share_one_instance_spaced_by_ii() -> None:
    def kernel(a: float, b: float) -> tuple[float, float, float, float]:
        return math.sin(a), math.cos(a), math.sin(b), math.cos(b)

    lir = build_lir(_run(kernel, mir_options(_CORDIC_OPTIONS)), "two_sincos_ii")
    _assert_two_firings_at_minimal_ii(lir, "fcordic")


def test_independent_atan2_share_one_instance_spaced_by_ii() -> None:
    def kernel(a: float, b: float, c: float, d: float) -> tuple[float, float]:
        return math.atan2(a, b), math.atan2(c, d)

    lir = build_lir(_run(kernel, mir_options(_CORDIC_OPTIONS)), "two_atan2_ii")
    _assert_two_firings_at_minimal_ii(lir, "fcordic")


def _assert_two_firings_at_minimal_ii(lir: Lir, mnemonic: str) -> None:
    assert _instance_counts(lir).get(mnemonic) == 1
    firings = sorted(_firings(lir, mnemonic), key=lambda op: op.issue_cycle)
    assert len(firings) == 2
    interval = firings[0].initiation_interval
    assert interval > 1
    # Spacing must be EXACTLY the II: under-spacing drops a transaction, over-spacing means the scheduler failed to
    # pack the second issue at the re-accept boundary -- both are regressions.
    assert firings[1].issue_cycle - firings[0].issue_cycle == interval


def test_inflight_source_install_fires_exactly_at_the_spilled_landing() -> None:
    # The equality boundary of the in-flight source classification: the entry's LAST op is a staged (latency >= 2),
    # error-port-free fadd, so the entry's issue-side envelope is that op's own write word (term = commit) and its
    # result spills at successor-local fetch_lag -- the deepest a received spill can land. The op-less pass-through
    # arm's install then fires EXACTLY at that landing (fire == landing; a read at a landing step returns the new
    # value), with the virtual commit negative and no push. `x` is read past the merge so the arm cannot coalesce, and
    # negated, which no producer's write carries, so the install stays a copy; value correctness on both paths rides
    # the model (RTL equivalence is covered by the cosim twin in test_install_landing).
    def passthrough(c: bool, a: float, b: float) -> tuple[float, float]:
        x = a + b
        if c:
            y = a / b
        else:
            y = -x
        return y * b, x

    lir = build_lir(_run(passthrough, mir_options(staged_fadd_options(FMT)), FMT), "inflight_equality")
    entry = lir.blocks[0]
    producer = next(op for op in entry.ops if op.inst.operator.name.startswith("fadd"))
    assert producer.latency >= 2, "the staged fadd must be deep enough for its word to set the entry envelope"
    assert entry.term_offset == producer.commit_cycle, "the entry envelope must be the producer's own write word"
    spilled_landing = successor_local_cycle(landing_cycle(producer.commit_cycle, lir.fetch_lag), entry.term_offset)
    assert spilled_landing == lir.fetch_lag, "the spill must land at the deepest legal step (successor-local 2)"
    copy = next(
        c
        for b in lir.blocks
        if not (b.ops or b.inline_ops)
        for c in b.copies
        if c.source.source == producer.writes[0].dst
    )
    assert copy.issue_cycle == 0, "a spilled source must not push the install (its virtual commit is negative)"
    assert copy.fire_step(lir.fetch_lag) == spilled_landing, "the install must fire exactly at the spilled landing"

    model = build_model(lir)
    for c in (True, False):
        for a, b in [(2.0, 4.0), (3.0, 1.5), (-1.0, 2.0)]:
            got = [float(v) for v in model.run(c, a, b)]
            y = a / b if c else -(a + b)
            assert abs(got[0] - y * b) < 1e-9 and abs(got[1] - (a + b)) < 1e-9, f"c={c} a={a} b={b}: {got}"
