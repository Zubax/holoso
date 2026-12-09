import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import zkf

from .._errors import UnsupportedConstruct
from .._mir import (
    ArmLanding,
    Mir,
    MirBranch,
    MirConst,
    MirOperation,
    MirStateRead,
    land_at_producer,
    predecessors,
    reverse_postorder,
    successors,
    thread_arm,
    threadable_arms,
)
from .._operators import BoolInversion, InlinePrimitive, PooledPrimitive
from .._type import BoolType, FloatType, IntType
from .._util import BlockId
from .._value import FloatValue, IntValue, WideValue, coerce_scalar
from ._ir import *
from ._mir_facts import mir_operation
from ._bankalloc import CoalescedLayout, allocate, converge
from ._build_base import BuildContext
from ._regalloc import RegallocTuning
from ._construct import (
    bool_operand,
    build_const_pool,
    build_inline_op,
    build_inputs,
    build_outputs,
    build_pooled_op,
    build_terminator,
    wide_operand,
    wide_type,
)
from ._layout import layout_blocks, pc_less, reorderings, schedule_blocks
from ._schedule import IssueOrder
from ._sources import steering

_logger = logging.getLogger(__name__)


def build(mir: Mir, module_name: str, fetch_stages: int, tuning: RegallocTuning) -> Lir:
    """
    Schedule, bind, and register-allocate selected MIR into a pipelined microprogram. A straight-line kernel is the
    degenerate single-`Ret`-block control-flow graph, so there is one build path for every kernel. `fetch_stages`
    is the control-fetch pipeline depth; the datapath lags the fetch by one less than it, the lag threaded throughout.
    """
    if fetch_stages != 3:
        raise ValueError(f"ucode_fetch_stages: only 3 is implemented so far, got {fetch_stages}")
    if not mir.outputs:
        raise UnsupportedConstruct("Synthesized kernel must produce at least one output value")
    _check_drives(mir)
    lir = _build_program(mir, module_name, fetch_stages - 1, tuning)
    names = [port.name for port in lir.ports]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise UnsupportedConstruct(f"duplicate port names in the module interface: {', '.join(duplicates)}")
    return lir


def _check_drives(mir: Mir) -> None:
    """
    Every primitive is timed by the block an instance running it alone renders, while an instance runs the block its
    whole set of primitives needs. Scheduling rests on both answering alike: primitives of one operator and immediates
    derive one drive, even across separate firings no fusion ever compares, and the drives one operator serves keep one
    timing or each holds a single transaction in flight, which is what keeps results leaving an instance in issue order.
    """
    used = {
        node.primitive.drive
        for node in mir.nodes.values()
        if isinstance(node, MirOperation) and isinstance(node.primitive, PooledPrimitive)
    }
    assert len({(drive.operator, drive.immediates) for drive in used}) == len(used), "one drive per immediate values"
    for operator in {drive.operator for drive in used}:
        timings = {drive.timing for drive in used if drive.operator == operator}
        assert len(timings) == 1 or all(t.initiation_interval >= t.latency >= 1 for t in timings), operator.name


def _prepare(mir: Mir, fetch_lag: int, orders: Mapping[BlockId, IssueOrder]) -> BuildContext:
    # HIR dead-code elimination drops every slot nothing reads, so a slot's register always opens on its live-in; the
    # allocator relies on that.
    read = {node.name for node in mir.nodes.values() if isinstance(node, MirStateRead)}
    assert all(slot.name in read for slot in mir.state_slots), "a state slot nothing reads reached the LIR"
    machine = {FloatType(mir.float_format), IntType(mir.int_format), BoolType()}
    assert all(node.scalar_type in machine for node in mir.nodes.values())
    # A branching block installs its phi arms at its tail, on every edge out of it, which is sound only where the merge
    # phis are dead on the other edges: across a forward edge, whose merge does not dominate the block, every use of
    # a merge phi lies past the merge. A back edge would overwrite a phi the loop still reads -- the branch condition
    # itself among them. The frontend's latches all jump, and arm threading threads forward only. A branch on a
    # constant never reaches here either: HIR pruning settles every decided branch.
    by_id = {block.id: block for block in mir.blocks}
    position = {bid: index for index, bid in enumerate(reverse_postorder(mir))}
    for mir_block in mir.blocks:
        if isinstance(mir_block.terminator, MirBranch):
            assert not isinstance(mir.nodes[mir_block.terminator.cond], MirConst), f"block {mir_block.id}"
            assert all(position[succ] > position[mir_block.id] for succ in successors(mir_block) if by_id[succ].phis)
    # The phi-residency premise -- a phi's register settles before any frame that reads it begins, so a phi source
    # is always settled (`_install_source_commit`) -- rests on every phi-bearing block being multi-predecessor, which
    # is what keeps overlap spills out of phi registers; a future pass emitting a phi into a single-predecessor block
    # would silently void that argument (the copy-ordering check in `Lir._check_block` does not read-gate installs
    # against in-flight landings), so the reliance is machine-checked here. It is also what keeps the schedules
    # independent of the install set (see `schedule_blocks`).
    preds = predecessors(mir)
    assert all(len(preds[block.id]) >= 2 for block in mir.blocks if block.phis)
    return BuildContext(mir, fetch_lag, schedule_blocks(mir, fetch_lag, orders), build_const_pool(mir))


def _pc_less(layout: CoalescedLayout) -> dict[BlockId, Arm]:
    ctx = layout.ctx
    working = {bid for bid, sched in ctx.schedules.block_sched.items() if sched.issue_cycle} | layout.copy_blocks()
    return pc_less(ctx.mir, ctx.schedules, working)


def _pc_spans(layout: CoalescedLayout) -> dict[BlockId, int]:
    """Each block's PC count in the program the layout lays out, zero for a block that takes none."""
    resolved, offsets = _pc_less(layout), layout.offsets.block_term_offset
    return {block.id: 0 if block.id in resolved else offsets[block.id] + 1 for block in layout.ctx.mir.blocks}


@dataclass(frozen=True, slots=True)
class _Thread:
    """Thread an install-only arm block out (`thread_arm`)."""

    arm: BlockId


@dataclass(frozen=True, slots=True)
class _Land:
    """Land a predecessor's residual phi arms at their producers (`land_at_producer`)."""

    keys: frozenset[ArmLanding]


@dataclass(frozen=True, slots=True)
class _Reorder:
    block: BlockId
    order: IssueOrder


type _Rewrite = _Thread | _Land | _Reorder


def _candidates(layout: CoalescedLayout, spans: dict[BlockId, int]) -> Iterator[_Rewrite]:
    """
    Each kind in reverse postorder of its block, reorderings last, so that none can cost a path a rewrite it had
    without them. A landing takes a predecessor's residual arms that a producer's write can carry -- an operation
    result under the identity or a boolean inversion; a float arm's sign is never written at its producer -- all
    together, its span shrinking only once its copies go.
    """
    mir = layout.ctx.mir
    landings: dict[BlockId, set[ArmLanding]] = {}
    for bank in (layout.wide_bank, layout.bool_bank):
        for pred, phi, value, conditioner in bank.residual_arms():
            writable = conditioner.is_identity or isinstance(conditioner, BoolInversion)
            if isinstance(mir.nodes[value], MirOperation) and writable:
                landings.setdefault(pred, set()).add(ArmLanding(phi, value, conditioner))
    yield from (_Thread(arm) for arm in threadable_arms(mir) if spans[arm])
    yield from (_Land(frozenset(landings[b])) for b in reverse_postorder(mir) if b in landings and spans[b])
    yield from (_Reorder(bid, order) for bid, order in reorderings(mir, layout.ctx.schedules, layout.ctx.fetch_lag))


def _realize(
    mir: Mir, landings: frozenset[ArmLanding], orders: Mapping[BlockId, IssueOrder], fetch_lag: int
) -> tuple[CoalescedLayout, frozenset[ArmLanding]]:
    """
    The install fixpoint converged with `landings` taken at their producers, less every landing whose twin still
    installs by a copy (it would only add a write) -- one kept earlier included, which a later rewrite can leave
    copying. Returns the layout and the landings it keeps.
    """
    while True:
        landed, twins = land_at_producer(mir, sorted(landings, key=lambda key: (key.phi, key.value)))
        layout = converge(_prepare(landed, fetch_lag, orders))
        copying = {
            value for bank in (layout.wide_bank, layout.bool_bank) for _p, _phi, value, _c in bank.residual_arms()
        }
        if not (still := {key for key in landings if twins[key] in copying}):
            return layout, landings
        _logger.info("Layout: %d landing(s) given up, their twins still installing by a copy", len(still))
        landings -= still


def _arranged(mir: Mir, fetch_lag: int) -> CoalescedLayout:
    """
    The install fixpoint converged with rewrites trialed on it, each judged by reconverging, scheduling and the
    fixpoint being cheap next to the coloring. Threading takes an install-only arm block out, its predecessor
    installing the arms instead, at what may cost elsewhere: the predecessor may drain where it overlapped, and a merge
    phi now occupies its register across the predecessor's boundary, where another arm may no longer coalesce onto it.
    Landing writes a predecessor's residual arms at their producers. Reordering issues a block's firings in an order
    that ends it sooner, at what it may cost a successor, which waits for the results spilled into it. A rewrite is
    kept where it shortens some block and lengthens none, a path being the sum of its blocks' PC spans; the registers,
    mux arms and operator instances (within each operator's configured count) it may cost are not weighed against the
    cycles. Each candidate is tried once.
    """
    landings = frozenset[ArmLanding]()
    orders: dict[BlockId, IssueOrder] = {}
    layout = converge(_prepare(mir, fetch_lag, orders))
    spans = _pc_spans(layout)
    tried: set[_Rewrite] = set()
    pending = _candidates(layout, spans)
    while (candidate := next(pending, None)) is not None:
        if candidate in tried:
            continue
        tried.add(candidate)
        # A threading is never undone, so the threaded graph is the base every landing is taken on afresh.
        trial_mir, trial_landings, trial_orders = mir, landings, orders
        match candidate:
            case _Thread(arm=arm):
                trial_mir, what = thread_arm(mir, arm), f"threading arm block {arm}"
            case _Land(keys=keys):
                trial_landings, what = landings | keys, f"landing {len(keys)} arm(s) at their producers"
            case _Reorder(block=block, order=order):
                trial_orders, what = orders | {block: order}, f"issuing block {block} in order {order.name}"
        trial, kept = _realize(trial_mir, trial_landings, trial_orders, fetch_lag)
        trial_spans = _pc_spans(trial)
        grown = sorted(bid for bid, span in trial_spans.items() if span > spans[bid])
        shrunk = sorted(bid for bid, span in spans.items() if span > trial_spans.get(bid, 0))
        pays = bool(shrunk) and not grown
        _logger.info("Layout: %s %s (blocks grown %s, shrunk %s)", what, "taken" if pays else "declined", grown, shrunk)
        if pays:
            mir, landings, orders, layout, spans = trial_mir, kept, trial_orders, trial, trial_spans
            pending = _candidates(layout, spans)
    return layout


def _build_program(mir: Mir, module_name: str, fetch_lag: int, tuning: RegallocTuning) -> Lir:
    """
    Schedule each block, pool operator instances across the mutually-exclusive blocks, thread arm blocks out, land
    merge arms at their producers and reorder blocks where that pays, color both register banks by hardware-frame
    liveness (reusing registers, coalescing state live-outs, orienting firings that read their operands either way
    round), install non-coalesced phi and slot live-outs by pc-gated copy, and lay the blocks out in the ROM, the
    transaction ending on every terminator arm that exits.
    """
    coalesced = _arranged(mir, fetch_lag)
    alloc = allocate(coalesced, tuning)
    ctx = coalesced.ctx
    mir = ctx.mir
    offsets = coalesced.offsets
    block_sched = ctx.schedules.block_sched
    consts, const_pool = ctx.const_pool.values, ctx.const_pool.entries

    blocks: list[LirBlock] = []
    for block in mir.blocks:
        sched = block_sched[block.id]
        # Operations split by primitive class, not by result bank; each issues as soon as its own operands have landed,
        # with no barrier.
        ops = [
            build_pooled_op(mir, members, sched, alloc, const_pool)
            for _, members in sorted(sched.firings.items(), key=lambda kv: (sched.issue_cycle[kv[0]], kv[0]))
        ]
        inline_ops = [
            build_inline_op(mir, vid, sched.issue_cycle[vid], alloc, const_pool)
            for vid in sorted(
                (v for v in sched.issue_cycle if isinstance(mir_operation(mir, v).primitive, InlinePrimitive)),
                key=lambda v: (sched.issue_cycle[v], v),
            )
        ]
        blocks.append(
            LirBlock(
                block.id,
                ops,
                inline_ops,
                alloc.copies.get(block.id, []),
                build_terminator(block.terminator, alloc),
                offsets.block_term_offset[block.id],
            )
        )

    assert {block.index for block in blocks if block.ops or block.inline_ops or block.copies} == {
        bid for bid, sched in block_sched.items() if sched.issue_cycle
    } | coalesced.copy_blocks()
    laid_out = layout_blocks(mir, blocks, _pc_less(coalesced))

    def encoded_reset(slot_name: str, scalar_type: FloatType | IntType, raw: float | int | bool) -> WideValue:
        value = coerce_scalar(scalar_type, raw, f"state slot {slot_name!r} reset")
        assert isinstance(value, (FloatValue, IntValue))
        return value

    wide_state_slots = [
        WideStateSlot(
            slot.name,
            RegRef(alloc.wide_slot_reg[slot.name]),
            encoded_reset(slot.name, wide_type(mir, slot.live_out), slot.reset_value),
            wide_operand(mir, slot.live_out, slot.conditioner, alloc, const_pool),
            alloc.wide_install[slot.name],
        )
        for slot in mir.state_slots
        if mir.nodes[slot.live_out].scalar_type.is_wide
    ]
    bool_state_slots = [
        BoolStateSlot(
            slot.name,
            BoolRegRef(alloc.bool_slot_reg[slot.name]),
            bool(slot.reset_value),
            bool_operand(mir, slot.live_out, alloc, slot.conditioner),
            alloc.bool_install[slot.name],
        )
        for slot in mir.state_slots
        if not mir.nodes[slot.live_out].scalar_type.is_wide
    ]
    outputs = build_outputs(mir, alloc, const_pool)
    lir = Lir(
        module_name=module_name,
        instances=_specialized_blocks(alloc.instances, laid_out),
        wide_consts=consts,
        float_format=mir.float_format,
        int_format=mir.int_format,
        wide_register_count=alloc.wide.nreg,
        inputs=build_inputs(mir, alloc),
        outputs=outputs,
        wide_state_slots=wide_state_slots,
        blocks=laid_out,
        bool_register_count=alloc.bool.nreg,
        bool_state_slots=bool_state_slots,
        fetch_lag=fetch_lag,
    )
    # The wide bank was allocated against the steering the emitter builds, arm for arm.
    emitted = steering(lir)
    assert (alloc.wide.read_arms, alloc.wide.write_arms) == (emitted.read, emitted.wide_write)
    _logger.info(
        "LIR: %d blocks, last PC %d, exits %s, min latency %d, min II %d, %d instances",
        len(lir.blocks),
        lir.last_pc,
        lir.exit_pcs,
        lir.min_latency,
        lir.min_initiation_interval,
        len(lir.instances),
    )
    return lir


def _specialized_blocks(instances: list[OperatorInstance], blocks: list[LirBlock]) -> dict[OperatorInstance, zkf.Block]:
    """Each instance's block, chosen by its operator from the primitives bound to it, which only allocation settles."""
    primitives: dict[OperatorInstance, set[PooledPrimitive]] = {inst: set() for inst in instances}
    for op in (op for block in blocks for op in block.ops):
        primitives[op.inst].update(primitive for primitive, _ in op.taps)
    chosen: dict[OperatorInstance, zkf.Block] = {}
    for inst in instances:
        block = inst.operator.instance_block(frozenset(primitives[inst]))
        kinds = ", ".join(sorted({type(primitive).__name__ for primitive in primitives[inst]}))
        unfrozen = inst.operator.block.config
        knobs = {name: value for name, value in block.config.items() if unfrozen.get(name) != value}
        if knobs:
            _logger.info("Instance %s renders its operator's block with %s for %s", inst.name, knobs, kinds)
        else:
            _logger.info("Instance %s renders its operator's block for %s", inst.name, kinds)
        chosen[inst] = block
    return chosen
