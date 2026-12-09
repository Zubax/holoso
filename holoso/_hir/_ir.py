"""HIR data model: an SSA value DAG arranged into a control-flow graph of basic blocks."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import assert_never

from .._util import BlockId, ValueId
from ._const import BoolConst, Const, FloatConst, IntConst
from ._operators import Operator
from ._types import BoolType, Type


@dataclass(frozen=True, slots=True)
class InPort:
    name: str
    type: Type


@dataclass(frozen=True, slots=True)
class Operation:
    operator: Operator
    operands: tuple[ValueId, ...]

    @property
    def type(self) -> Type:
        return self.operator.signature.result_type


@dataclass(frozen=True, slots=True)
class StateRead:
    """
    The live-in value of a persistent state slot: the content of its register at the start of a transaction, carried
    over from the previous transaction (or the reset snapshot on the first one). Interned per slot, so every read of the
    same attribute before it is first rewritten shares one value. A state read is an entry-block value: it is resident
    from the start of the transaction and therefore dominates every block.
    """

    slot: str
    type: Type


@dataclass(frozen=True, slots=True)
class Phi:
    """
    An SSA merge at a block's entry: one `(predecessor_block, value)` arm per incoming control edge. A phi is the one
    node permitted to reference values that do not dominate its own block -- each arm value is live-out of its
    predecessor. Phis are never interned; each merge is a distinct value.
    """

    type: Type
    arms: tuple[tuple[BlockId, ValueId], ...]


type Node = InPort | Const | Operation | StateRead | Phi


def references(node: Node) -> tuple[ValueId, ...]:
    """The one place that knows, so a use count or a liveness cannot miss an operand."""
    match node:
        case Operation(operands=operands):
            return operands
        case Phi(arms=arms):
            return tuple(value for _, value in arms)
        case InPort() | Const() | StateRead():
            return ()
        case _ as unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class Jump:
    target: BlockId


@dataclass(frozen=True, slots=True)
class Branch:
    cond: ValueId
    if_true: BlockId
    if_false: BlockId


@dataclass(frozen=True, slots=True)
class Ret:
    """Commit the persistent state-writes and outputs and finish the transaction. The sole function exit."""


type Terminator = Jump | Branch | Ret


def successors(block: Block) -> list[BlockId]:
    match block.terminator:
        case Jump(target=target):
            return [target]
        case Branch(if_true=if_true, if_false=if_false):
            return [if_true, if_false]
        case Ret():
            return []
        case _:
            assert_never(block.terminator)


def predecessors(blocks: list[Block]) -> dict[BlockId, set[BlockId]]:
    preds: dict[BlockId, set[BlockId]] = {block.id: set() for block in blocks}
    for block in blocks:
        for target in successors(block):
            preds[target].add(block.id)
    return preds


@dataclass(frozen=True, slots=True)
class Block:
    """
    Inputs, constants, and state reads are entry-global and appear in no block's `operations`.
    """

    id: BlockId
    phis: tuple[ValueId, ...]
    operations: tuple[ValueId, ...]
    terminator: Terminator


def rename_predecessor(nodes: dict[ValueId, Node], phis: Iterable[ValueId], old: BlockId, new: BlockId) -> None:
    for vid in phis:
        phi = nodes[vid]
        assert isinstance(phi, Phi)
        nodes[vid] = Phi(phi.type, tuple((new if pred == old else pred, value) for pred, value in phi.arms))


def renumber(hir: Hir) -> Hir:
    """
    Compact block ids to a dense 0..n-1 range, rewriting terminator targets and phi-arm predecessors. The CFG passes
    (pruning, fusion, nested-if folding, if-conversion, merge threading) delete blocks and leave gaps; the downstream
    rebuild machinery relies on dense ids. Every block-deleting pass ends here, so this is also where its phi arms are
    checked against the edited graph.
    """
    new_id = {block.id: index for index, block in enumerate(hir.blocks)}
    if all(old == new for old, new in new_id.items()):
        validate_phi_predecessors(hir)
        return hir
    nodes = dict(hir.nodes)
    for vid, node in hir.nodes.items():
        if isinstance(node, Phi):
            nodes[vid] = Phi(type=node.type, arms=tuple((new_id[pred], value) for pred, value in node.arms))

    def retarget(terminator: Terminator) -> Terminator:
        match terminator:
            case Jump(target=target):
                return Jump(target=new_id[target])
            case Branch(cond=cond, if_true=if_true, if_false=if_false):
                return Branch(cond=cond, if_true=new_id[if_true], if_false=new_id[if_false])
            case Ret():
                return terminator
            case _:
                assert_never(terminator)

    blocks = [
        Block(id=new_id[block.id], phis=block.phis, operations=block.operations, terminator=retarget(block.terminator))
        for block in hir.blocks
    ]
    renumbered = replace(hir, nodes=nodes, blocks=blocks)
    validate_phi_predecessors(renumbered)
    return renumbered


def validate_phi_predecessors(hir: Hir) -> None:
    """
    Every phi must carry exactly one arm per CFG predecessor of its block. Checked by the builder and by the passes that
    edit blocks by hand, so a never-closed loop-header phi or a stale arm crashes at its source rather than
    miscompiling downstream.
    """
    preds = predecessors(hir.blocks)
    for block in hir.blocks:
        for phi_id in block.phis:
            phi = hir.nodes[phi_id]
            assert isinstance(phi, Phi)
            arm_preds = sorted(pred for pred, _ in phi.arms)
            assert arm_preds == sorted(preds[block.id]), f"phi {phi_id} in block {block.id} has arms from {arm_preds}"


@dataclass(frozen=True, slots=True)
class OutputPort:
    name: str
    value: ValueId


@dataclass(frozen=True, slots=True)
class StateSlot:
    """
    A persistent state register backing a written instance attribute. `reset_value` is the typed snapshot taken from
    the instance at synthesis time and loaded at module reset; `live_out` is the value the attribute holds at the
    function exit (often a phi merging the value across paths) and that must reside in the slot's register at the
    transaction boundary. Observability is not a slot property: a public attribute is exposed by a separate
    `state_<attr>` output port that the frontend emits alongside the slot.
    """

    name: str
    reset_value: Const
    live_out: ValueId


@dataclass(frozen=True, slots=True)
class Hir:
    """
    The value DAG, the CFG (`blocks[0]` is the entry), ordered inputs, named outputs, and persistent state slots;
    control flow is structured and reducible with a single exit.
    """

    nodes: dict[ValueId, Node]
    blocks: list[Block]
    input_ids: list[ValueId]
    outputs: list[OutputPort]
    state_slots: list[StateSlot]

    @property
    def entry(self) -> BlockId:
        return self.blocks[0].id

    def external_value_references(self) -> list[ValueId]:
        """
        Every value referenced from outside the value DAG: outputs, state live-outs, branch conditions. With the in-DAG
        operand and phi-arm references, the complete use-site set for a use-count.
        """
        refs = [out.value for out in self.outputs] + [slot.live_out for slot in self.state_slots]
        for block in self.blocks:
            if isinstance(block.terminator, Branch):
                refs.append(block.terminator.cond)
        return refs

    def use_counts(self) -> dict[ValueId, int]:
        """Total reference count per value across every use site: operation operands, phi arms, external references."""
        counts: dict[ValueId, int] = {vid: 0 for vid in self.nodes}
        for node in self.nodes.values():
            for referenced in references(node):
                counts[referenced] += 1
        for vid in self.external_value_references():
            counts[vid] += 1
        return counts


@dataclass
class _BlockUnderConstruction:
    phis: list[ValueId]
    operations: list[ValueId]
    terminator: Terminator | None


class HirBuilder:
    """
    Builds an Hir. The first block is the entry. Inputs, constants, and state reads are entry-global
    (constants and state reads are interned so identical ones share an id); operations are interned within their block,
    so an identical expression evaluated in two sibling arms stays two distinct values (only the taken arm runs).
    Phis are never interned. A block is sealed by jump / branch / ret.
    """

    def __init__(self) -> None:
        self._nodes: dict[ValueId, Node] = {}
        self._global_intern: dict[Node, ValueId] = {}  # constants and state reads (entry-global)
        self._block_intern: dict[tuple[BlockId, Node], ValueId] = {}  # operations, scoped to their block
        self._blocks: list[_BlockUnderConstruction] = []
        self._cur: BlockId | None = None
        self._input_ids: list[ValueId] = []
        self._outputs: list[OutputPort] = []
        self._state_slots: list[StateSlot] = []

    def block(self) -> BlockId:
        """The first block created is the entry. Does not move the builder's position."""
        bid = len(self._blocks)
        self._blocks.append(_BlockUnderConstruction(phis=[], operations=[], terminator=None))
        if self._cur is None:
            self._cur = bid
        return bid

    def position_at(self, block: BlockId) -> None:
        self._cur = block

    @property
    def current_block(self) -> BlockId:
        assert self._cur is not None
        return self._cur

    def set_terminator(self, block: BlockId, terminator: Terminator) -> None:
        self._blocks[block].terminator = terminator

    def jump(self, target: BlockId) -> None:
        self.set_terminator(self.current_block, Jump(target))

    def branch(self, cond: ValueId, if_true: BlockId, if_false: BlockId) -> None:
        assert isinstance(self.type_of(cond), BoolType)
        self.set_terminator(self.current_block, Branch(cond, if_true, if_false))

    def ret(self) -> None:
        self.set_terminator(self.current_block, Ret())

    def _fresh(self, node: Node) -> ValueId:
        vid = len(self._nodes)
        self._nodes[vid] = node
        return vid

    def _global(self, node: Node) -> ValueId:
        vid = self._global_intern.get(node)
        if vid is None:
            vid = self._fresh(node)
            self._global_intern[node] = vid
        return vid

    def type_of(self, vid: ValueId) -> Type:
        return self._nodes[vid].type

    def input(self, name: str, type: Type) -> ValueId:
        # Input ports are never interned: each parameter is a distinct, ordered port.
        vid = self._fresh(InPort(name, type))
        self._input_ids.append(vid)
        return vid

    def state_read(self, slot: str, type: Type) -> ValueId:
        # Interned globally: repeated live-in reads of a slot share one value, resident from the transaction's start.
        return self._global(StateRead(slot, type))

    def state_slot(self, name: str, reset_value: Const, live_out: ValueId) -> None:
        assert reset_value.type == self.type_of(live_out)
        self._state_slots.append(StateSlot(name, reset_value, live_out))

    def const_node(self, const: Const) -> ValueId:
        return self._global(const)

    def float_const(self, value: float) -> ValueId:
        return self.const_node(FloatConst(float(value)))

    def bool_const(self, value: bool) -> ValueId:
        return self.const_node(BoolConst(bool(value)))

    def int_const(self, value: int) -> ValueId:
        return self.const_node(IntConst(int(value)))

    def operation(self, operator: Operator, operands: list[ValueId]) -> ValueId:
        signature = operator.signature
        operand_types = tuple(self.type_of(operand) for operand in operands)
        assert operand_types == signature.operand_types, f"{operator.mnemonic} over {operand_types}"
        node = Operation(operator, tuple(operands))
        vid = self._block_intern.get((self.current_block, node))
        if vid is None:
            vid = self._fresh(node)
            self._block_intern[(self.current_block, node)] = vid
            if operator.mirror is not None:
                a, b, *rest = node.operands
                self._block_intern[(self.current_block, Operation(operator.mirror, (b, a, *rest)))] = vid
            self._blocks[self.current_block].operations.append(vid)
        return vid

    def phi(self, type: Type, arms: list[tuple[BlockId, ValueId]]) -> ValueId:
        assert all(self.type_of(arm) == type for _, arm in arms)
        vid = self._fresh(Phi(type, tuple(arms)))
        self._blocks[self.current_block].phis.append(vid)
        return vid

    def set_phi_arms(self, phi: ValueId, arms: list[tuple[BlockId, ValueId]]) -> None:
        """
        Close a loop-header phi created with the arms known when its header was lowered, once the loop body -- which
        references it as the loop-carried value -- has been. This is the one forward reference in HIR construction;
        `finish` validates that the phi was closed.
        """
        node = self._nodes[phi]
        assert isinstance(node, Phi)
        assert all(self.type_of(arm) == node.type for _, arm in arms)
        self._nodes[phi] = Phi(node.type, tuple(arms))

    def output(self, name: str, value: ValueId) -> None:
        self._outputs.append(OutputPort(name, value))

    def finish(self) -> Hir:
        assert self._blocks
        blocks: list[Block] = []
        for bid, ub in enumerate(self._blocks):
            assert ub.terminator is not None, f"block {bid} is not sealed"
            blocks.append(Block(bid, tuple(ub.phis), tuple(ub.operations), ub.terminator))
        hir = Hir(
            nodes=dict(self._nodes),
            blocks=blocks,
            input_ids=list(self._input_ids),
            outputs=list(self._outputs),
            state_slots=list(self._state_slots),
        )
        validate_phi_predecessors(hir)
        return hir
