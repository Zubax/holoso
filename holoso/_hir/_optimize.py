"""HIR optimization pipeline."""

import logging

from . import _dce, _fuse, _if_convert, _linear, _nested_ifs, _prune, _reciprocal, _strength_reduce, _thread_merges
from ._ir import Hir

_logger = logging.getLogger(__name__)


def optimize(hir: Hir, ifconv_max_ops: int) -> Hir:
    """
    Run all hardware-agnostic HIR optimizations to a fixpoint. Every pass is another's input, so no fixed ordering is
    right and the round simply repeats until it leaves the graph untouched. The budget asserts that convergence
    instead of trusting it, since an oscillating pair of rewrites would otherwise hang.

    The sharing passes wait for the round to SETTLE, each for its own reason. Reciprocal sharing reads a liveness,
    which a value about to die misleads. A sum answer rounds an exact ratio once, and taken over a sum the round has
    not finished exposing it rounds away what the settled sum still carries: `x + 1e-20*x` answered as `x` before the
    `- x` behind a merge joins it cancels to nothing, where the settled sum is `1e-20*x`. Settled, not merely swept
    once: an if-converted diamond leaves a select over two equal arms that the NEXT round folds, and only then does
    its condition's cone die and its arm join the sum it feeds. Each is swept after, so the one behind it reads a
    liveness its own rewrites have not left stale.

    This reduces, and the only build it declines is one that pruning proves never returns.
    """
    # A sharing rewrite deletes an addition or a division, so it fires at most once per node, each firing costing
    # a round to canonicalize and another to settle again.
    budget = 4 * (len(hir.blocks) + len(hir.nodes)) + 2
    spent = 0
    while True:
        spent += 1
        assert spent <= budget, "the optimization round is oscillating rather than converging"
        previous = hir
        hir = _strength_reduce.run(hir)
        hir = _prune.run(hir) or hir
        hir = _fuse.run(hir) or hir
        hir = _nested_ifs.run(hir, ifconv_max_ops) or hir
        hir = _if_convert.run(hir, ifconv_max_ops) or hir
        hir = _thread_merges.run(hir) or hir
        hir = _dce.eliminate_dead_code(hir)
        if hir != previous:
            continue
        hir = _linear.run(hir)
        # Swept between the two: the second would otherwise read a liveness the first has just invalidated.
        hir = _dce.eliminate_dead_code(hir)
        hir = _reciprocal.run(hir)
        hir = _dce.eliminate_dead_code(hir)
        if hir == previous:
            _logger.info(
                "HIR optimization: settled after %d of at most %d round(s); %d block(s), %d node(s) remain",
                spent,
                budget,
                len(hir.blocks),
                len(hir.nodes),
            )
            return hir
