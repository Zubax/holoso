"""
A boolean value's polarity is settled once all of its readers are known. Inverting is free on either side of a
register: a producer inverts in the LUT that drives it, and a reader in the one it feeds, except on a merge arm, where
a read through an inversion is a copy into the merged register that no coalescing can remove.

A relation and its complement over the same operands in one block (`a < b` beside `a >= b`) are one flag of one
firing, so they become one value, held in one register, the complement read through an inversion. Then a value every
reader would invert lands inverted instead and each reader reads it plain; a value read both ways, or by a branch
(which reads its condition plain, exchanging its targets for a NOT), keeps the polarity the kernel spelled. Nothing
re-merges after this: the LIR build may give a merge arm a second landing of a value it cannot coalesce, a twin of the
producer this pass would have merged (`land_at_producer`).
"""

import logging
from dataclasses import replace
from functools import partial

from .._operators import BoolInversion, PortConditioner, Primitive
from .._util import ValueId
from ._ir import Mir, MirOperation, map_reads, reads, reverse_postorder

_logger = logging.getLogger(__name__)

type _Redirect = dict[ValueId, tuple[ValueId, BoolInversion | None]]
"""A value -> the value read in its place, and the inversion that composes into each read of a boolean one."""


def _read(redirect: _Redirect, vid: ValueId, conditioner: PortConditioner) -> tuple[ValueId, PortConditioner]:
    if vid not in redirect:
        return vid, conditioner
    target, inversion = redirect[vid]
    if inversion is not None:
        assert isinstance(conditioner, BoolInversion)
        conditioner = BoolInversion(invert=conditioner.invert != inversion.invert)
    return target, conditioner


def _redirected(mir: Mir, redirect: _Redirect) -> Mir:
    """Every read redirected per `redirect`; a value read in another's place leaves the graph."""
    dropped = {vid for vid, (target, _) in redirect.items() if target != vid}
    return map_reads(mir, partial(_read, redirect), dropped)


def _merge_equivalents(mir: Mir) -> Mir:
    """
    Operations of one block over the same primitive, operands and conditioners are one value, read through an
    inversion where their polarities differ. Reverse postorder visits a value before its readers, so one pass sees
    what each merge makes equal.
    """
    redirect: _Redirect = {}
    operations = {block.id: block.operations for block in mir.blocks}
    for bid in reverse_postorder(mir):
        kept: dict[tuple[Primitive, tuple[tuple[ValueId, PortConditioner], ...]], ValueId] = {}
        for vid in operations[bid]:
            node = mir.nodes[vid]
            assert isinstance(node, MirOperation)
            operands = zip(node.operands, node.operand_conditioners, strict=True)
            other = kept.setdefault((node.primitive, tuple(_read(redirect, *operand) for operand in operands)), vid)
            if other != vid:
                other_node = mir.nodes[other]
                assert isinstance(other_node, MirOperation)
                redirect[vid] = (other, _relative(node.output_inversion, other_node.output_inversion))
    if redirect:
        _logger.info("Polarity: %d operation(s) read as another of their block, or as its complement", len(redirect))
    return _redirected(mir, redirect)


def _land_inverted(mir: Mir) -> Mir:
    boolean = [(vid, conditioner) for vid, conditioner in reads(mir) if isinstance(conditioner, BoolInversion)]
    plain = {vid for vid, conditioner in boolean if not conditioner.invert}
    flipped = {
        vid
        for vid, conditioner in boolean
        if conditioner.invert and vid not in plain and isinstance(mir.nodes[vid], MirOperation)
    }
    if not flipped:
        return mir
    _logger.info("Polarity: %d boolean result(s) land inverted, every reader wanting the complement", len(flipped))
    nodes = dict(mir.nodes)
    for vid in flipped:
        node = nodes[vid]
        assert isinstance(node, MirOperation) and node.output_inversion is not None
        nodes[vid] = replace(node, output_inversion=BoolInversion(invert=not node.output_inversion.invert))
    return _redirected(replace(mir, nodes=nodes), {vid: (vid, BoolInversion(invert=True)) for vid in flipped})


def _relative(inversion: BoolInversion | None, other: BoolInversion | None) -> BoolInversion | None:
    """How a value of `inversion` reads off a register holding the same result under `other`; None for a wide one."""
    if inversion is None or other is None:
        assert inversion is None and other is None
        return None
    return BoolInversion(invert=inversion.invert != other.invert)


def settle_polarity(mir: Mir) -> Mir:
    return _land_inverted(_merge_equivalents(mir))
