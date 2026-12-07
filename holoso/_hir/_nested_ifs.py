"""
Nested tests that leave for one place: `if x: if y: ...` is `if x and y: ...` wherever the inner test is all the outer
arm holds and the other edges of the two branches lead to the same block. The rewrite leaves one branch with two arms
where there were two branches, which is what lets if-conversion collapse a branch whose early exit meets the end of its
own arm. The inner test then runs on every path, so, as for if-conversion, its operations must be speculatable and the
combined test must fit the budget; the combined test grows as tests fold into a chain, so the budget bounds what the
shortest path through the chain computes in vain.
"""

from dataclasses import dataclass, replace
import logging

from .._util import BlockId, ValueId
from ._if_convert import speculatable
from ._ir import Block, Branch, Hir, Jump, Operation, Phi, predecessors, renumber, validate_phi_predecessors
from ._operators import SELECT, BoolAnd, BoolNot, Operator

_logger = logging.getLogger(__name__)


def _landing(
    blocks: dict[BlockId, Block], preds: dict[BlockId, set[BlockId]], source: BlockId, edge: BlockId
) -> BlockId:
    """
    The predecessor an edge arrives at its destination from: the block the edge enters, where that block only passes the
    edge on.
    """
    block = blocks[edge]
    passes = preds[edge] == {source} and not block.phis and not block.operations and isinstance(block.terminator, Jump)
    return edge if passes else source


def _destination(blocks: dict[BlockId, Block], landing: BlockId, edge: BlockId) -> BlockId:
    terminator = blocks[landing].terminator
    return terminator.target if landing == edge and isinstance(terminator, Jump) else edge


@dataclass(frozen=True, slots=True)
class _Nest:
    """
    An outer branch and the inner test it enters, which leaves for the block the outer branch's other edge leads to,
    `shared`, and `goes_on` elsewhere. Each edge into `shared` arrives from its landing, the block it passes through.
    """

    outer: Block
    test: Block
    goes_on: BlockId
    skip: BlockId
    shared: BlockId
    outer_landing: BlockId
    inner_landing: BlockId


def _find(hir: Hir, max_ops: int) -> _Nest | None:
    preds = predecessors(hir.blocks)
    blocks = {block.id: block for block in hir.blocks}
    for outer in hir.blocks:
        if not isinstance(outer.terminator, Branch):
            continue
        own = _test_size(hir, outer)
        sides = (outer.terminator.if_true, outer.terminator.if_false)
        for test_id, skip in (sides, sides[::-1]):
            test = blocks[test_id]
            if test_id in (outer.id, skip) or preds[test_id] != {outer.id} or not isinstance(test.terminator, Branch):
                continue
            if test.phis:  # merging one value, which pruning has yet to fold
                continue
            if own + len(test.operations) > max_ops or not speculatable(hir, test):
                continue
            outer_landing = _landing(blocks, preds, outer.id, skip)
            shared = _destination(blocks, outer_landing, skip)
            inner = (test.terminator.if_true, test.terminator.if_false)
            for leaves, goes_on in (inner, inner[::-1]):
                inner_landing = _landing(blocks, preds, test.id, leaves)
                if leaves != goes_on and _destination(blocks, inner_landing, leaves) == shared != goes_on:
                    return _Nest(outer, test, goes_on, skip, shared, outer_landing, inner_landing)
    return None


def _test_size(hir: Hir, block: Block) -> int:
    """The operations of the block that its branch condition depends on."""
    assert isinstance(block.terminator, Branch)
    inside, cone, pending = set(block.operations), set[ValueId](), [block.terminator.cond]
    while pending:
        vid = pending.pop()
        if vid in inside and vid not in cone:
            cone.add(vid)
            node = hir.nodes[vid]
            assert isinstance(node, Operation)
            pending.extend(node.operands)
    return len(cone)


def _fold(hir: Hir, nest: _Nest) -> Hir:
    outer, test, goes_on = nest.outer, nest.test, nest.goes_on
    blocks = {block.id: block for block in hir.blocks}
    assert isinstance(outer.terminator, Branch) and isinstance(test.terminator, Branch)
    nodes = dict(hir.nodes)
    minted: list[ValueId] = []

    def mint(operator: Operator, *operands: ValueId) -> ValueId:
        vid = max(nodes) + 1
        nodes[vid] = Operation(operator, operands)
        minted.append(vid)
        return vid

    entered = outer.terminator.cond if outer.terminator.if_true == test.id else mint(BoolNot(), outer.terminator.cond)
    stays = test.terminator.cond if test.terminator.if_true == goes_on else mint(BoolNot(), test.terminator.cond)
    both = mint(BoolAnd(), entered, stays)
    for vid in blocks[nest.shared].phis:
        phi = nodes[vid]
        assert isinstance(phi, Phi)
        arms = dict(phi.arms)
        inside, outside = arms.pop(nest.inner_landing), arms[nest.outer_landing]
        if inside != outside:
            arms[nest.outer_landing] = mint(SELECT[phi.type], entered, inside, outside)
        nodes[vid] = Phi(phi.type, tuple(arms.items()))
    for vid in blocks[goes_on].phis:
        phi = nodes[vid]
        assert isinstance(phi, Phi)
        nodes[vid] = Phi(phi.type, tuple((outer.id if pred == test.id else pred, value) for pred, value in phi.arms))
    folded = Block(
        outer.id, outer.phis, (*outer.operations, *test.operations, *minted), Branch(both, goes_on, nest.skip)
    )
    dropped = {test.id, nest.inner_landing}
    return replace(
        hir, nodes=nodes, blocks=[folded if b.id == outer.id else b for b in hir.blocks if b.id not in dropped]
    )


def run(hir: Hir, max_ops: int) -> Hir | None:
    assert max_ops >= 0
    folded = 0
    while (found := _find(hir, max_ops)) is not None:
        hir = _fold(hir, found)
        folded += 1
    if not folded:
        return None
    _logger.info("Nested ifs: %d inner test(s) folded into the branch around them", folded)
    hir = renumber(hir)
    validate_phi_predecessors(hir)
    return hir
