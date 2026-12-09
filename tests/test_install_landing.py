"""
Where a phi-arm install fires relative to its source, pinned on the settled LIR by one directed kernel per placement
rule: a source settled at block entry (an input, a state read, a result an earlier block has landed) installs at the
work makespan without a push; a computed source that is not its block's last work fits at the work makespan as well,
while one that is pushes the install a step past it; and a source still in flight from the overlapping entry is read
only once it lands. A misplaced install that leaves the outputs alone on the vectors passes every value comparison, so
the placements are pinned structurally, and most pins check their kernel's values beside them. A cosimulation covers
the boundary where an install fires exactly at its source's landing, the one place the model and the RTL could disagree
within a cycle.
"""

import dataclasses

import pytest

import holoso
from holoso import FloatFormat
from holoso._eel import lower as lower_frontend
from holoso._lir import InlineScheduledOp, Lir, LirBlock, PooledScheduledOp, RegRef
from holoso._lir import landing_cycle
from holoso._lir._ir import BoolCopy, WideCopy
from holoso._mir import lower as lower_to_mir

from ._cosim import run_cosim
from ._examples import SPECS, ExampleSpec
from ._modelref import (
    staged_fadd_options,
    build_lir,
    mir_options,
    default_mir,
    default_options,
    DEFAULT_UNROLL_MAX_TRIPS,
    block_makespan,
)
from .hdl.hdl_common import SIMULATORS


def _build(spec: ExampleSpec) -> Lir:
    return build_lir(
        lower_to_mir(
            lower_frontend(spec.make_kernel(), DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(spec.options(spec.formats[0]))
        ),
        spec.name,
    )


def _block_ops(block: LirBlock) -> list[PooledScheduledOp | InlineScheduledOp]:
    return [*block.ops, *block.inline_ops]


def _work_makespan(block: LirBlock) -> int:
    return max((op.commit_cycle for op in _block_ops(block)), default=0)


def _sources_own_result(block: LirBlock, copy: WideCopy | BoolCopy, fetch_lag: int) -> bool:
    """
    Whether `copy` reads a result of its own block. The register alone cannot tell, since registers are reused: an op
    of the block may take over the source register only after the copy has read it.
    """
    fire = copy.fire_step(fetch_lag)
    pooled = [(write.dst, op.commit_cycle) for op in block.ops for write in op.writes]
    inline = [(op.write.dst, op.commit_cycle) for op in block.inline_ops]
    return any(
        dst == copy.source.source and landing_cycle(commit, fetch_lag) <= fire for dst, commit in pooled + inline
    )


def _foreign_landings(lir: Lir, block: LirBlock, reg: RegRef) -> list[int]:
    """Every PC, over every path, at which an operator of another block lands a result in `reg`."""
    return [
        pc
        for src in lir.blocks
        if src is not block
        for op in src.ops
        if any(write.dst == reg for write in op.writes)
        for pc in lir.write_landing_pcs(src, op)
    ]


def _frame(lir: Lir, block: LirBlock) -> range:
    return range(lir.block_base[block.index], lir.block_base[block.index] + block.term_offset + 1)


class _InputArmSource:
    """
    A phi arm that passes an INPUT through: `b` is settled at block entry, so the install needs no read-first
    sampling, and `b` is read past the merge so the arm cannot coalesce. Dedicated rather than probed off a bundled
    example, whose shape may drift.
    """

    def __call__(self, c: bool, a: float, b: float) -> float:
        if c:
            y = a / b  # a non-speculatable division keeps this a real branch, not an if-converted select
        else:
            y = b
        return y * b


def test_input_sourced_install_is_settled() -> None:
    """
    The generalization beyond literal constants: a register source resident at block entry has nothing to
    read-first, so the install fires at the work makespan with no read-first push -- exactly like a constant. Pin that
    an INPUT-sourced install is present and so placed, matched by its source register against the input loads.
    Constant, input-register, and state-read installs are three distinct mechanisms; the other two have their own pins.
    """
    fmt = FloatFormat(8, 36)
    lir = build_lir(
        lower_to_mir(lower_frontend(_InputArmSource().__call__, DEFAULT_UNROLL_MAX_TRIPS).hir, default_mir(fmt)),
        "input_arm_source",
    )
    input_regs = {load.dst for load in lir.inputs}
    input_sourced = [(b, x) for b in lir.blocks for x in b.copies if x.source.source in input_regs]
    assert input_sourced, "the input-sourced install is gone; the kernel shape changed"
    for b, x in input_sourced:
        assert x.issue_cycle == _work_makespan(b), "a settled source must install at the work makespan, unpushed"


def test_computed_copy_not_last_work_fits_at_work_makespan() -> None:
    """
    A computed-source phi-arm copy whose source is NOT the block's last-committing work installs at the work makespan
    (landing read-first at the boundary), not one step past it. recip_newton's loop body is the canonical case: the
    copy y <- y_next sources y_next, while delta = y_next - y is the block's last work. Assert the block makespan
    equals the work makespan (no +1), with read-first/value correctness pinned by the example-reference and cosim
    suites. (y_next feeds the later delta, so it is not the block's last work; install_issue_cycle's in-block +1
    triggers only for a copy whose source IS the last work, pinned below.)
    """
    lir = _build(next(s for s in SPECS if s.name == "recip_newton"))
    bodies = [b for b in lir.blocks if any(_sources_own_result(b, c, lir.fetch_lag) for c in b.copies)]
    assert bodies, "recip_newton no longer has a computed-source phi-arm copy; the kernel shape changed"
    for b in bodies:
        work = _work_makespan(b)
        assert block_makespan(b) == work, (
            f"recip_newton block {b.index}: a computed copy still pushes the makespan ({block_makespan(b)} > work "
            f"{work}) -- the loop-carried install pin regressed to the conservative +1"
        )


class _HoldOrUpdateBool:
    """
    A boolean state held on one arm and updated on the other: `out` takes the STATE READ `self.s` when `c` is
    false and `a and b` when true. No bundled example installs a state read as a phi arm, so this pins the third
    settled source kind (after constants and inputs).
    """

    def __init__(self) -> None:
        self.s = False

    def __call__(self, a: bool, b: bool, c: bool) -> tuple[bool, bool]:
        out = self.s
        if c:
            out = a and b
        self.s = a
        return out, self.s


def test_state_read_sourced_install_is_settled() -> None:
    """
    A phi arm that is a STATE READ is resident at block entry (the slot register holds it from the start), so its
    tail install is settled -- the generalization's third source kind. A zero if-conversion budget keeps the diamond
    a real branch, so the hold arm installs `self.s` by a PC-gated boolean copy rather than collapsing to a select.
    Pin both that the install sources the slot register at the work makespan, unpushed, and -- the black-box teeth --
    that the held value is the OLD state across a hold/update sweep, which an early-read or clobbered state-read
    install would corrupt (the model vs a fresh Python reference, schedule-independent).
    """
    options = dataclasses.replace(default_options(FloatFormat(6, 18)), ifconv_max_ops=0)
    lir = build_lir(
        lower_to_mir(lower_frontend(_HoldOrUpdateBool().__call__, DEFAULT_UNROLL_MAX_TRIPS).hir, mir_options(options)),
        "hold_or_update_bool",
    )
    slot_regs = {slot.reg for slot in lir.bool_state_slots}
    held = [
        (blk, x) for blk in lir.blocks for x in blk.copies if isinstance(x, BoolCopy) and x.source.source in slot_regs
    ]
    assert held, "the state-read phi arm did not install as a boolean copy"
    for blk, x in held:
        assert x.issue_cycle == _work_makespan(blk), "a state-read source must install at the work makespan, unpushed"

    model = holoso.synthesize(
        _HoldOrUpdateBool().__call__, options, name="hold_or_update_bool"
    ).numerical_model.elaborate()
    reference = _HoldOrUpdateBool()
    for a, b, c in [(True, True, False), (False, True, False), (True, True, True), (False, False, False)]:
        assert tuple(bool(v) for v in model.run(a, b, c)) == reference(a, b, c)


class _LiveThroughArm:
    """
    A non-coalesced phi arm whose source SPILLS IN: the overlapping entry's deep chain keeps `x` in flight past the
    entry's shrunk terminator, so it lands inside the pass-through `else` arm's own frame; `x` is used past the
    merge so it interferes with the phi and the arm cannot coalesce, and the arm negates it, which no producer's write
    carries, so the install stays a copy. No bundled example has this in-flight-source shape.
    """

    def __call__(self, c: bool, a: float, b: float) -> float:
        x = a * b
        x = x * b
        x = x * b
        x = x * b
        x = x * b  # x commits deep in the entry, far past the pass-through predecessor's own makespan
        if c:
            y = a / x  # a non-speculatable division keeps this a real branch, not an if-converted select
        else:
            y = -x  # pass-through: the arm source is the entry's x, not a value of this predecessor block
        return y * x  # x is used past the merge, so it interferes with y's phi and the arm does not coalesce


def test_cross_block_source_install_read_gates_on_the_spilled_landing() -> None:
    """
    The directed pin for an install whose source arrives as an IN-FLIGHT SPILL: the overlapping entry's deep chain
    spills `x` past its shrunk terminator, landing at the pass-through arm's local step 1, and the arm's install
    sources it. The placement must be exact: the source's write lands inside the arm's own frame, the install fires
    at or after that landing, and it is NOT pushed past the work makespan (the virtual commit is negative, so the
    install issues at the makespan and its fire strictly follows the landing here; the fire == landing equality
    boundary has its own shape elsewhere).
    Value correctness rides the public model against exact Python below; the interference
    residence shares the same single `_install_source_commit`, so the placement pinned here is also the residence's
    frame.
    """
    fmt = FloatFormat(8, 36)
    ops = default_mir(fmt)
    kernel = _LiveThroughArm().__call__
    lir = build_lir(
        lower_to_mir(lower_frontend(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, ops),
        "live_through_arm",
    )
    input_regs = {load.dst for load in lir.inputs}
    cross = [
        (blk, c)
        for blk in lir.blocks
        if not _block_ops(blk)
        for c in blk.copies
        if isinstance(c.source.source, RegRef) and c.source.source not in input_regs
    ]
    assert cross, "the kernel no longer exercises an in-flight-source install in an op-less arm; the shape changed"
    for blk, c in cross:
        assert isinstance(source := c.source.source, RegRef)
        spilled = [pc for pc in _foreign_landings(lir, blk, source) if pc in _frame(lir, blk)]
        assert spilled, "the source must be in flight: its write lands inside the arm's own frame"
        assert lir.block_base[blk.index] + c.fire_step(lir.fetch_lag) == max(spilled) + 1, "read-gated on the landing"
        assert c.issue_cycle == 0, "an in-flight source must not push the install past the (empty) work makespan"
        assert c.landing(lir.fetch_lag) == blk.term_offset, "the install lands read-first at the drained boundary"

    model = holoso.synthesize(kernel, default_options(fmt), name="live_through_arm").numerical_model.elaborate()
    for taken in (True, False):
        for a in (2.0, 5.0, 0.5, 9.0, 1.5):
            for b in (0.5, 2.0, 4.0, 0.25):  # a power of two keeps every quotient, and so every value, exact
                assert float(model.run(taken, a, b)[0]) == kernel(taken, a, b), (taken, a, b)


class _LastWorkArmSource:
    """
    A non-coalesced phi arm whose source IS its branch block's own LAST-committing work. In the taken arm `q = a / b`
    is the block's only (hence last) op, copied straight into the merged `r`; `q` is also read at the join
    (`r * q`), so it interferes with `r` and the copy cannot coalesce. The copy's source therefore commits at the
    block makespan, so the install must read-first ONE step past it -- exercising install_issue_cycle's in-block +1
    branch, which no bundled example reaches (recip_newton's loop-carried copy feeds a later op, so its source is never
    the block's last work).
    """

    def __call__(self, c: bool, a: float, b: float) -> float:
        if c:
            q = a / b  # the taken block's only/last op, copied into the merged r below
            r = -q  # negated, which no producer's write carries, so the install stays a copy
        else:
            q = b / a
            r = b
        return r * q  # q is live past the merge, so r's arm copy (r <- q) cannot coalesce


def test_computed_copy_at_last_work_takes_the_terminator_cycle() -> None:
    """
    The dual of `test_computed_copy_not_last_work_fits_at_work_makespan`: when a non-coalesced copy's source IS the
    block's last-committing work, the install must read-first one step past it, so the block makespan is the work
    makespan + 1. This pins install_issue_cycle's in-block +1 branch -- load-bearing but reached by no bundled example,
    so a later change cannot silently drop it (miscompiling this shape) without failing here. The pushed install's
    landing is one step past the work landing, so the block drains one terminator cycle later. Value correctness is
    held by the public model against exact Python.
    """
    fmt = FloatFormat(8, 36)
    ops = default_mir(fmt)
    kernel = _LastWorkArmSource().__call__
    lir = build_lir(
        lower_to_mir(lower_frontend(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, ops),
        "last_work_arm",
    )
    # Selected by register alone, independent of the placement under test: the pass-through arm's copy source `b` is
    # read at the tail, so no operation of that arm can take over its register.
    pushed = [
        blk
        for blk in lir.blocks
        if any(c.source.source == w.dst for c in blk.copies for op in blk.ops for w in op.writes)
    ]
    assert pushed, "the last-work copy is gone; the kernel shape changed"
    for blk in pushed:
        assert block_makespan(blk) == _work_makespan(blk) + 1, "a last-work copy source must push the makespan by one"
        assert blk.term_offset == landing_cycle(block_makespan(blk), lir.fetch_lag), "the push drains one step later"

    model = holoso.synthesize(kernel, default_options(fmt), name="last_work_arm").numerical_model.elaborate()
    for c in (True, False):
        for a in (2.0, 0.5, 8.0, 0.25, 1.0):
            for b in (4.0, 0.25, 2.0, 0.5):  # powers of two keep every quotient, and so every value, exact
                assert float(model.run(c, a, b)[0]) == kernel(c, a, b), (c, a, b)


class _DrainedForeignArm:
    """
    A pass-through arm whose source is computed in the ENTRY and fully lands inside the entry's own frame (the
    entry's long tail keeps its terminator past the early product's landing), so the source is SETTLED at the arm --
    the imu_fusion `valid == False` shape. The test pins that the source lands before the arm begins and that its
    install fires at the empty work makespan, unpushed. The arm negates the source, which no producer's write carries,
    so the install stays a copy.
    """

    def __call__(self, c: bool, a: float, b: float) -> tuple[float, float]:
        x = a * b
        z = ((x + a) * b + a) * b
        if c:
            y = a / b
        else:
            y = -x
        return y * b, z + x  # x stays live past the merge, so the pass-through arm cannot coalesce


def test_drained_foreign_source_install_is_settled() -> None:
    fmt = FloatFormat(8, 36)
    ops = default_mir(fmt)
    kernel = _DrainedForeignArm().__call__
    lir = build_lir(lower_to_mir(lower_frontend(kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, ops), "drained_foreign_arm")
    input_regs = {load.dst for load in lir.inputs}
    arms = [
        (b, c)
        for b in lir.blocks
        if not _block_ops(b)
        for c in b.copies
        if isinstance(c.source.source, RegRef) and c.source.source not in input_regs
    ]
    assert arms, "the foreign-op-sourced pass-through install is gone; the kernel shape changed"
    entry = lir.blocks[lir.entry]
    for blk, copy in arms:
        assert isinstance(source := copy.source.source, RegRef)
        (producer,) = [
            op
            for op in entry.ops
            if any(write.dst == source for write in op.writes) and {opnd.source for opnd in op.operands} <= input_regs
        ]
        assert max(lir.write_landing_pcs(entry, producer)) < lir.block_base[blk.index], "it lands before the arm begins"
        assert copy.issue_cycle == 0, "a settled source must not push the install past the empty work makespan"
        assert blk.term_offset == landing_cycle(0, lir.fetch_lag), "the block drains at the unpushed landing"

    model = holoso.synthesize(kernel, default_options(fmt), name="drained_foreign_arm").numerical_model.elaborate()
    for c in (True, False):
        for a in (2.0, -1.5, 0.5):
            for b in (4.0, 0.5, 0.25):  # a power of two keeps every quotient, and so every value, exact
                assert [float(value) for value in model.run(c, a, b)] == list(kernel(c, a, b)), (c, a, b)


class _InflightEquality:
    """
    The public-API twin of the equality-boundary structural pin (test_schedule): with the staged fadd as the entry's
    last op, its result spills at successor-local fetch_lag and the pass-through arm's install fires exactly AT that
    landing. The cosim below verifies the within-cycle write-then-read equivalence of the model and the RTL at this
    boundary, which no value-only comparison can isolate. The arm negates `x`, which no producer's write carries, so
    the install stays a copy.
    """

    def __call__(self, c: bool, a: float, b: float) -> tuple[float, float]:
        x = a + b
        if c:
            y = a / b
        else:
            y = -x
        return y * b, x


@pytest.mark.cosim
@pytest.mark.parametrize("sim", SIMULATORS)
def test_inflight_equality_cosim(sim: str) -> None:
    """
    RTL == model at the in-flight equality boundary in lockstep: an install firing exactly at its source's landing
    must read the just-landed value within that cycle in both backends -- a within-cycle write-then-read agreement
    no value-only comparison isolates.
    """
    fmt = FloatFormat(8, 36)
    eq_vectors = [{"c": c, "a": a, "b": b} for c in (True, False) for a, b in [(2.0, 4.0), (3.0, 1.5), (-1.0, 2.0)]]
    result = holoso.synthesize(_InflightEquality().__call__, staged_fadd_options(fmt), name="inflight_equality_seam")
    run_cosim(sim, result, eq_vectors)
