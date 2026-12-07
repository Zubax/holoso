"""
A firing reads its operands in one order, so two operations of one drive that read the same pair in opposite orders
need a firing each until the operands of one are exchanged. Those with no mirror set the order, and the others follow:
an integer subtraction keeps the order it was written in, and the comparisons of the pair that ride on its flags turn
round. A minimum and a maximum have no mirror that answers the same bits, but the fastmath charter lets them answer
either operand on a tie, so one of them does follow another that reads the pair the other way round.
"""

import logging
from dataclasses import replace

from .._operators import PooledPrimitive
from ._ir import FiringKey, Mir, MirOperation

_logger = logging.getLogger(__name__)


def align_operand_orders(mir: Mir) -> Mir:
    nodes = dict(mir.nodes)
    for block in mir.blocks:
        pairs = [
            (node.primitive, vid, node)
            for vid in block.operations
            if isinstance(node := mir.nodes[vid], MirOperation)
            and isinstance(node.primitive, PooledPrimitive)
            and len(node.operands) == 2
        ]
        firings: set[FiringKey] = set()
        for primitive, vid, node in sorted(pairs, key=lambda pair: pair[0].mirrored is not None):
            drive, reads = node.firing
            exchanged = primitive.exchanged
            if (drive, reads) in firings or (drive, reads[::-1]) not in firings or exchanged is None:
                firings.add((drive, reads))
            else:
                assert exchanged.drive == primitive.drive and exchanged.signature == primitive.signature
                nodes[vid] = replace(
                    node,
                    primitive=exchanged,
                    operands=node.operands[::-1],
                    operand_conditioners=node.operand_conditioners[::-1],
                )
    if changed := sum(nodes[vid] is not node for vid, node in mir.nodes.items()):
        _logger.info("Operand order: %d operation(s) exchanged to share the firing of another", changed)
    return replace(mir, nodes=nodes)
