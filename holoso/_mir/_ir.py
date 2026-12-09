"""Selected mid-level IR (MIR): hardware primitives with typed scalar sidebands, arranged into a CFG."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import assert_never

from .._operators import (
    BoolInversion,
    Drive,
    PooledPrimitive,
    PortConditioner,
    Primitive,
    identity_conditioner,
)
from .._errors import UnsupportedConstruct
from .._type import BoolType, FloatFormat, FloatType, IntFormat, IntType, ScalarType
from .._util import BlockId, ValueId, reverse_postorder_of


@dataclass(frozen=True, slots=True)
class MirInput:
    name: str
    scalar_type: ScalarType


@dataclass(frozen=True, slots=True)
class MirStateRead:
    """The slot's live-in: its register content at the start of the transaction."""

    name: str
    scalar_type: ScalarType


def degrades(value: float, fmt: FloatFormat) -> bool:
    """
    Whether a literal encodes to zero or infinity and so is not the number written. Asked of the encoding: a coarse
    mantissa can round a magnitude up past the double range, where its value would not say it.
    """
    if not math.isfinite(value) or value == 0.0:
        return False
    encoded = fmt.encode(value)
    return encoded.is_zero or encoded.is_inf


def _refuse_unholdable(value: float | int | bool, scalar_type: ScalarType, what: str) -> None:
    """
    A value the machine must hold is refused where its encoding is not the number written; saturation is what the
    arithmetic does, never what a literal does.
    """
    match scalar_type:
        case FloatType(fmt=fmt):
            assert type(value) is float
            if degrades(value, fmt):
                degraded = float(fmt.encode(value))
                raise UnsupportedConstruct(f"{what} {value!r} degrades to {degraded!r} in {fmt}; widen wexp or rescale")
        case IntType(fmt=fmt):
            assert type(value) is int
            if not fmt.fits(value):
                raise UnsupportedConstruct(f"{what} {value} does not fit {fmt}; raise wint_min")
        case BoolType():
            assert type(value) is bool


@dataclass(frozen=True, slots=True)
class MirConst:
    scalar_type: ScalarType
    value: float | int | bool

    def __post_init__(self) -> None:
        _refuse_unholdable(self.value, self.scalar_type, "constant")
        # ZKF has no negative zero, and neither does HIR; normalizing here keeps the pool from ever holding one.
        if isinstance(self.scalar_type, FloatType):
            object.__setattr__(self, "value", self.value + 0.0)


def _check_conditioner(conditioner: PortConditioner, port_type: ScalarType) -> None:
    """Port conditioner must be the type's own: sign control for floats, inversion for bools, identity for ints."""
    assert isinstance(conditioner, type(identity_conditioner(port_type)))


type FiringKey = tuple[Drive, tuple[tuple[ValueId, PortConditioner], ...]]


@dataclass(frozen=True, slots=True)
class MirOperation:
    """
    One use of a selected primitive, producing its one value, a boolean one through its `output_inversion`. A wide
    result is never conditioned at its producer -- its sign folds into whatever reads it -- so the inversion is present
    exactly for a boolean result. Operations sharing one block, drive, operands, and operand conditioners fuse into a
    single firing at LIR build -- a multi-output module computes all its results at once.
    """

    primitive: Primitive
    operands: tuple[ValueId, ...]
    operand_conditioners: tuple[PortConditioner, ...]
    output_inversion: BoolInversion | None
    scalar_type: ScalarType = field(init=False, compare=False)

    def __post_init__(self) -> None:
        signature = self.primitive.signature
        assert len(self.operands) == signature.arity
        assert len(self.operand_conditioners) == signature.arity
        for position, (conditioner, operand_type) in enumerate(
            zip(self.operand_conditioners, signature.operand_types, strict=True)
        ):
            _check_conditioner(conditioner, operand_type)
            # What the declaration licenses: an operand whose sign the primitive cannot observe carries the identity,
            # so every conditioned view of one value names one node.
            assert position not in self.primitive.unconditioned_operands or conditioner.is_identity
        result_type = signature.result_type
        assert (self.output_inversion is None) == result_type.is_wide
        object.__setattr__(self, "scalar_type", result_type)

    @property
    def firing(self) -> FiringKey:
        """
        What the firing of a pooled primitive reads: the operations of one block that read alike are one firing,
        whatever output and inversion each of them answers through.
        """
        assert isinstance(self.primitive, PooledPrimitive)
        return self.primitive.drive, tuple(zip(self.operands, self.operand_conditioners, strict=True))


@dataclass(frozen=True, slots=True)
class MirOutput:
    name: str
    value: ValueId
    conditioner: PortConditioner


@dataclass(frozen=True, slots=True)
class MirStateSlot:
    """A persistent slot register holding `live_out` at the transaction boundary."""

    name: str
    reset_value: float | int | bool
    live_out: ValueId
    conditioner: PortConditioner


@dataclass(frozen=True, slots=True)
class MirPhi:
    """
    An SSA merge at a block's entry: one `(predecessor_block, value, conditioner)` arm per incoming edge, of one
    scalar type. The arm conditioner is the type's own sideband, applied when the arm value is installed: a folded
    sign control on a float arm (`y = -x` on one branch), an optional inversion on a boolean arm (`f = not g`),
    and nothing at all on an integer arm, which has no free sideband to fold into.
    """

    scalar_type: ScalarType
    arms: tuple[tuple[BlockId, ValueId, PortConditioner], ...]

    def __post_init__(self) -> None:
        for _pred, _value, conditioner in self.arms:
            _check_conditioner(conditioner, self.scalar_type)


type MirNode = MirInput | MirStateRead | MirConst | MirOperation | MirPhi


@dataclass(frozen=True, slots=True)
class MirJump:
    target: BlockId


@dataclass(frozen=True, slots=True)
class MirBranch:
    cond: ValueId
    if_true: BlockId
    if_false: BlockId


@dataclass(frozen=True, slots=True)
class MirRet:
    """The sole function exit: commit state-writes and outputs."""


type MirTerminator = MirJump | MirBranch | MirRet


@dataclass(frozen=True, slots=True)
class MirBlock:
    """`operations` is straight-line in evaluation order; `phis` merge at block entry."""

    id: BlockId
    phis: tuple[ValueId, ...]
    operations: tuple[ValueId, ...]
    terminator: MirTerminator


@dataclass(frozen=True, slots=True)
class Mir:
    """A selected graph arranged into a CFG of basic blocks; `blocks[0]` is the entry."""

    float_format: FloatFormat
    int_format: IntFormat
    nodes: dict[ValueId, MirNode]
    blocks: list[MirBlock]
    input_ids: list[ValueId]
    outputs: list[MirOutput]
    state_slots: list[MirStateSlot]

    def __post_init__(self) -> None:
        # One phi arm per predecessor edge, whoever built or rewrote the graph.
        preds = predecessors(self)
        for block in self.blocks:
            for vid in block.phis:
                phi = self.nodes[vid]
                assert isinstance(phi, MirPhi)
                assert sorted(pred for pred, _, _ in phi.arms) == sorted(preds[block.id]), f"phi {vid} arms"

    @property
    def entry(self) -> BlockId:
        return self.blocks[0].id

    @property
    def ret_block(self) -> BlockId:
        """The id of the sole function-exit block (a kernel has exactly one `MirRet`)."""
        return next(block.id for block in self.blocks if isinstance(block.terminator, MirRet))


def successors(block: MirBlock) -> list[BlockId]:
    match block.terminator:
        case MirJump(target=target):
            return [target]
        case MirBranch(if_true=if_true, if_false=if_false):
            return [if_true, if_false]
        case MirRet():
            return []
        case _:
            assert_never(block.terminator)


def predecessors(mir: Mir) -> dict[BlockId, list[BlockId]]:
    """Per block, the source of every edge into it: a branch with both arms on one block counts twice."""
    preds: dict[BlockId, list[BlockId]] = {block.id: [] for block in mir.blocks}
    for block in mir.blocks:
        for succ in successors(block):
            preds[succ].append(block.id)
    return preds


def reverse_postorder(mir: Mir) -> list[BlockId]:
    return reverse_postorder_of(mir.entry, {block.id: successors(block) for block in mir.blocks})


def threadable_arms(mir: Mir) -> list[BlockId]:
    """
    The blocks `thread_arm` may take out, in reverse postorder: each does nothing but jump FORWARD into a merge with
    phis, from a sole predecessor that is not already the merge's. Its predecessor then installs the merge phis' arms
    on every edge out of it, which is sound because the merge does not dominate the predecessor: every use of a merge
    phi is dominated by the merge, so none is reachable from the predecessor except through the merge, which redefines
    it.
    """
    preds = predecessors(mir)
    order = reverse_postorder(mir)
    position = {bid: i for i, bid in enumerate(order)}
    by_id = {block.id: block for block in mir.blocks}
    arms: list[BlockId] = []
    for bid in order:
        block = by_id[bid]
        if block.operations or not isinstance(block.terminator, MirJump) or len(preds[bid]) != 1:
            continue
        merge = block.terminator.target
        if by_id[merge].phis and position[merge] > position[bid] and preds[bid][0] not in preds[merge]:
            arms.append(bid)
    return arms


def thread_arm(mir: Mir, arm: BlockId) -> Mir:
    """
    Thread out one of the `threadable_arms`: its sole predecessor goes straight to the merge, whose phis take the
    block's arms from the predecessor instead.
    """
    assert arm in threadable_arms(mir)
    by_id = {block.id: block for block in mir.blocks}
    block = by_id[arm]
    assert isinstance(block.terminator, MirJump)
    merge = block.terminator.target
    (pred,) = predecessors(mir)[arm]

    def retarget(target: BlockId) -> BlockId:
        return merge if target == arm else target

    match by_id[pred].terminator:
        case MirJump(target=target):
            terminator: MirTerminator = MirJump(retarget(target))
        case MirBranch(cond=cond, if_true=if_true, if_false=if_false):
            terminator = MirBranch(cond, retarget(if_true), retarget(if_false))
        case unexpected:
            assert False, unexpected
    nodes = dict(mir.nodes)
    for vid in by_id[merge].phis:
        phi = nodes[vid]
        assert isinstance(phi, MirPhi)
        nodes[vid] = replace(phi, arms=tuple((pred if p == arm else p, v, c) for p, v, c in phi.arms))
    blocks = [replace(other, terminator=terminator) if other.id == pred else other for other in mir.blocks]
    return replace(mir, nodes=nodes, blocks=[other for other in blocks if other.id != arm])


type Read = Callable[[ValueId, PortConditioner], tuple[ValueId, PortConditioner]]
"""A read of a value under a conditioner -> the value and conditioner read in its place."""


def map_reads(mir: Mir, read: Read, dropped: set[ValueId]) -> Mir:
    """
    Every read site -- operand, phi arm, branch, output and state slot -- through `read`; `dropped` leaves. A branch
    reads its condition plain, so a read redirected through an inversion takes the other target instead.
    """
    nodes = {}
    for vid, node in mir.nodes.items():
        if vid in dropped:
            continue
        match node:
            case MirOperation(operands=operands, operand_conditioners=conditioners):
                pairs = [
                    read(operand, conditioner) for operand, conditioner in zip(operands, conditioners, strict=True)
                ]
                node = replace(
                    node, operands=tuple(v for v, _ in pairs), operand_conditioners=tuple(c for _, c in pairs)
                )
            case MirPhi(arms=arms):
                node = replace(node, arms=tuple((pred, *read(value, c)) for pred, value, c in arms))
        nodes[vid] = node
    blocks = []
    for block in mir.blocks:
        terminator = block.terminator
        if isinstance(terminator, MirBranch):
            cond, inversion = read(terminator.cond, BoolInversion())
            assert isinstance(inversion, BoolInversion)
            if_true, if_false = terminator.if_true, terminator.if_false
            terminator = MirBranch(cond, *((if_false, if_true) if inversion.invert else (if_true, if_false)))
        operations = tuple(vid for vid in block.operations if vid not in dropped)
        blocks.append(replace(block, operations=operations, terminator=terminator))
    outputs = []
    for out in mir.outputs:
        value, conditioner = read(out.value, out.conditioner)
        outputs.append(replace(out, value=value, conditioner=conditioner))
    slots = []
    for slot in mir.state_slots:
        live_out, conditioner = read(slot.live_out, slot.conditioner)
        slots.append(replace(slot, live_out=live_out, conditioner=conditioner))
    return replace(mir, nodes=nodes, blocks=blocks, outputs=outputs, state_slots=slots)


def reads(mir: Mir) -> list[tuple[ValueId, PortConditioner]]:
    """Every read of a value with the conditioner it applies, at the read sites `map_reads` rewrites."""
    found: list[tuple[ValueId, PortConditioner]] = []

    def record(vid: ValueId, conditioner: PortConditioner) -> tuple[ValueId, PortConditioner]:
        found.append((vid, conditioner))
        return vid, conditioner

    map_reads(mir, record, set())
    return found


@dataclass(frozen=True, slots=True)
class ArmLanding:
    """A phi, the value an arm of it takes, and the conditioner the arm applies."""

    phi: ValueId
    value: ValueId
    conditioner: PortConditioner


def land_at_producer(mir: Mir, landings: list[ArmLanding]) -> tuple[Mir, dict[ArmLanding, ValueId]]:
    """
    Give each landing a write of its own at the producer: a twin of the operation computing the value, in its block
    right after it, carrying the arm's conditioner at its write (an inversion composed into a boolean result's), and
    every arm of the phi taking that value under that conditioner reads the twin instead. A pooled twin is a second
    landing of its original's port from the same firing, an inline one a second write of the same expression. An
    original no longer read leaves the graph. Returns the graph and each landing's twin.
    """
    nodes = dict(mir.nodes)
    fresh = max(nodes) + 1
    twins: dict[ArmLanding, ValueId] = {}
    after: dict[ValueId, list[ValueId]] = {}
    assert len(set(landings)) == len(landings)
    for landing in landings:
        value, conditioner = landing.value, landing.conditioner
        node = mir.nodes[value]
        assert isinstance(node, MirOperation)
        inversion = node.output_inversion
        if isinstance(conditioner, BoolInversion):
            assert inversion is not None
            inversion = BoolInversion(invert=inversion.invert != conditioner.invert)
        else:
            assert conditioner.is_identity, "a wide result is never conditioned at its producer"
        nodes[fresh] = replace(node, output_inversion=inversion)
        twins[landing] = fresh
        after.setdefault(value, []).append(fresh)
        fresh += 1
    for phi in {landing.phi for landing in twins}:
        node = nodes[phi]
        assert isinstance(node, MirPhi)
        arms = tuple(
            (
                (pred, twins[ArmLanding(phi, value, cond)], identity_conditioner(node.scalar_type))
                if ArmLanding(phi, value, cond) in twins
                else (pred, value, cond)
            )
            for pred, value, cond in node.arms
        )
        nodes[phi] = replace(node, arms=arms)
    read = {vid for vid, _conditioner in reads(replace(mir, nodes=nodes))}
    unread = {value for value in after if value not in read}
    blocks = []
    for block in mir.blocks:
        operations: list[ValueId] = []
        for vid in block.operations:
            if vid not in unread:
                operations.append(vid)
            operations.extend(after.get(vid, ()))
        blocks.append(replace(block, operations=tuple(operations)))
    for value in unread:
        del nodes[value]
    return replace(mir, nodes=nodes, blocks=blocks), twins


@dataclass
class _MirBlockUC:
    phis: list[ValueId]
    operations: list[ValueId]
    terminator: MirTerminator | None


class MirBuilder:
    """
    Builds a selected CFG. The first block is the entry. Inputs, constants, and state reads are entry-global
    (constants and state reads interned); operations are interned within their block; phis are never interned. A block
    is sealed by jump / branch / ret.
    """

    def __init__(self, float_format: FloatFormat, int_format: IntFormat) -> None:
        self._float_format = float_format
        self._int_format = int_format
        self._nodes: dict[ValueId, MirNode] = {}
        self._global_intern: dict[MirStateRead | MirConst, ValueId] = {}
        self._block_intern: dict[tuple[BlockId, MirOperation], ValueId] = {}
        self._blocks: list[_MirBlockUC] = []
        self._cur: BlockId | None = None
        self._input_ids: list[ValueId] = []
        self._outputs: list[MirOutput] = []
        self._state_slots: list[MirStateSlot] = []

    def block(self) -> BlockId:
        bid = len(self._blocks)
        self._blocks.append(_MirBlockUC(phis=[], operations=[], terminator=None))
        if self._cur is None:
            self._cur = bid
        return bid

    def position_at(self, block: BlockId) -> None:
        self._cur = block

    @property
    def _current_block(self) -> BlockId:
        assert self._cur is not None
        return self._cur

    def _set_terminator(self, block: BlockId, terminator: MirTerminator) -> None:
        self._blocks[block].terminator = terminator

    def jump(self, target: BlockId) -> None:
        self._set_terminator(self._current_block, MirJump(target))

    def branch(self, cond: ValueId, if_true: BlockId, if_false: BlockId) -> None:
        assert isinstance(self._type_of(cond), BoolType)
        self._set_terminator(self._current_block, MirBranch(cond, if_true, if_false))

    def ret(self) -> None:
        self._set_terminator(self._current_block, MirRet())

    def _fresh(self, node: MirNode) -> ValueId:
        vid = len(self._nodes)
        self._nodes[vid] = node
        return vid

    def _global(self, node: MirStateRead | MirConst) -> ValueId:
        vid = self._global_intern.get(node)
        if vid is None:
            vid = self._fresh(node)
            self._global_intern[node] = vid
        return vid

    def _type_of(self, vid: ValueId) -> ScalarType:
        return self._nodes[vid].scalar_type

    def input(self, name: str, scalar_type: ScalarType) -> ValueId:
        vid = self._fresh(MirInput(name, scalar_type))
        self._input_ids.append(vid)
        return vid

    def state_read(self, name: str, scalar_type: ScalarType) -> ValueId:
        return self._global(MirStateRead(name, scalar_type))

    def const(self, value: float | int | bool, scalar_type: ScalarType) -> ValueId:
        return self._global(MirConst(scalar_type, value))

    def operation(
        self,
        primitive: Primitive,
        operands: list[ValueId],
        operand_conditioners: list[PortConditioner],
        output_inversion: BoolInversion = BoolInversion(),
    ) -> ValueId:
        """
        Append a use of a primitive producing its value, a boolean one through `output_inversion`, interned by the whole
        node within the current block, so two relations over one comparator firing -- or two rounding modes over one
        operand -- stay distinct values while identical taps collapse; only `land_at_producer`, after selection, adds a
        twin.
        """
        signature = primitive.signature
        assert len(operands) == signature.arity
        assert len(operand_conditioners) == signature.arity
        assert all(
            self._type_of(operand) == expected
            for operand, expected in zip(operands, signature.operand_types, strict=True)
        )
        # Normalized BEFORE interning, so every conditioned view of one unconditioned operand interns to a
        # single value. Discarding the transform is what the declaration licenses: it cannot be observed.
        operand_conditioners = [
            identity_conditioner(operand_type) if position in primitive.unconditioned_operands else conditioner
            for position, (conditioner, operand_type) in enumerate(
                zip(operand_conditioners, signature.operand_types, strict=True)
            )
        ]
        wide = signature.result_type.is_wide
        assert not (wide and output_inversion.invert), "a wide result is never conditioned at its producer"
        inversion = None if wide else output_inversion
        node = MirOperation(primitive, tuple(operands), tuple(operand_conditioners), inversion)
        key = (self._current_block, node)
        vid = self._block_intern.get(key)
        if vid is None:
            vid = self._fresh(node)
            self._block_intern[key] = vid
            self._blocks[self._current_block].operations.append(vid)
        return vid

    def _check_phi_arms(self, scalar_type: ScalarType, arms: list[tuple[BlockId, ValueId, PortConditioner]]) -> None:
        """A mistyped arm escapes the conditioner check: the wrong family picks its matching conditioner too."""
        assert all(self._type_of(value) == scalar_type for _pred, value, _conditioner in arms)

    def phi(self, scalar_type: ScalarType, arms: list[tuple[BlockId, ValueId, PortConditioner]]) -> ValueId:
        self._check_phi_arms(scalar_type, arms)
        vid = self._fresh(MirPhi(scalar_type=scalar_type, arms=tuple(arms)))
        self._blocks[self._current_block].phis.append(vid)
        return vid

    def set_phi_arms(self, phi: ValueId, arms: list[tuple[BlockId, ValueId, PortConditioner]]) -> None:
        """
        Replace a phi's arms: closes a loop-header phi created with the arms lowered so far, once the latch value is (a
        back edge references a body value defined after the header in the lowering order).
        """
        node = self._nodes[phi]
        assert isinstance(node, MirPhi)
        self._check_phi_arms(node.scalar_type, arms)
        self._nodes[phi] = MirPhi(scalar_type=node.scalar_type, arms=tuple(arms))

    def output(self, name: str, value: ValueId, conditioner: PortConditioner) -> None:
        scalar_type = self._type_of(value)
        _check_conditioner(conditioner, scalar_type)
        self._outputs.append(MirOutput(name, value, conditioner))

    def state_slot(
        self, name: str, reset_value: float | int | bool, live_out: ValueId, conditioner: PortConditioner
    ) -> None:
        scalar_type = self._type_of(live_out)
        _check_conditioner(conditioner, scalar_type)
        _refuse_unholdable(reset_value, scalar_type, f"state slot {name!r} reset")
        self._state_slots.append(MirStateSlot(name, reset_value, live_out, conditioner))

    def finish(self) -> Mir:
        assert self._blocks
        blocks: list[MirBlock] = []
        for bid, ub in enumerate(self._blocks):
            assert ub.terminator is not None, f"block {bid} is not sealed"
            blocks.append(MirBlock(bid, tuple(ub.phis), tuple(ub.operations), ub.terminator))
        return Mir(
            float_format=self._float_format,
            int_format=self._int_format,
            nodes=dict(self._nodes),
            blocks=blocks,
            input_ids=list(self._input_ids),
            outputs=list(self._outputs),
            state_slots=list(self._state_slots),
        )
