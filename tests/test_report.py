"""
The HTML report's schedule, drawn at the PCs the LIR places things on: the dataflow edges of a result that spills into
several arms, and the control-transfer arrows. Every synthesis renders the report, so nothing here renders it merely to
see that it renders.
"""

from holoso._backend.html._residence import residence
from holoso import FloatFormat
from holoso._eel import lower
from holoso._lir import RegRef
from holoso._mir import lower as lower_to_mir
from ._modelref import build_lir, default_mir, DEFAULT_UNROLL_MAX_TRIPS, overlap_spill_kernel

_FMT = FloatFormat(8, 36)


def test_report_draws_per_arm_edges_for_a_multi_arm_spill() -> None:
    # Regression (P3b): under cross-block overlap a result spills into BOTH single-pred arms, landing at a distinct PC
    # in each (Lir.write_landing_pcs). The schedule must draw that result's dataflow edges (and ops chip) on EVERY arm's
    # landing row, not only the first -- else the non-fall-through arm shows a bare commit cell with no provenance and
    # the report is not path-exact. Crash-before: edges/chips anchored only to landing_pcs[0], so the second arm's
    # landing cell never appeared as an edge source.
    import json

    from holoso._backend.html._schedule import render_schedule

    lir = build_lir(
        lower_to_mir(lower(overlap_spill_kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, default_mir(_FMT)),
        "overlap_spill",
    )
    html = render_schedule(lir)
    marker = "var data = "
    payload, _ = json.JSONDecoder().raw_decode(html, html.index(marker) + len(marker))
    edge_sources = {edge[0] for edge in payload["edges"]}

    checked = 0
    for block in lir.blocks:
        for op in block.ops:
            for write in op.writes:
                if not isinstance(write.dst, RegRef):
                    continue
                landing_pcs = lir.write_landing_pcs(block, op)
                if len(landing_pcs) <= 1:
                    continue
                for pc in landing_pcs:  # a wide register's column ordinal is its index (the wide bank renders first)
                    cell = f"g{write.dst.index}_{pc}"
                    assert cell in edge_sources, f"no dataflow edge anchored to the arm landing cell {cell}"
                checked += 1
    assert checked > 0, "overlap_spill_kernel produced no multi-arm spill -- the regression is vacuous"


def test_control_arrows_anchor_at_the_terminator_pc() -> None:
    # Regression (HTML report exactness): the grid row axis is the model fetch PC, so a control-transfer arrow must root
    # at the terminator PC (where the redirect mux reads the condition register and that register's residence ends) and
    # point at the destination block's base PC -- no fetch_lag offset. Crash-before: the arrow rooted fetch_lag rows
    # below the terminator, where the condition register is already dead, so its dotted feed pointed at a blank cell.
    from holoso._backend.html._schedule import _control_arrows

    lir = build_lir(
        lower_to_mir(lower(overlap_spill_kernel, DEFAULT_UNROLL_MAX_TRIPS).hir, default_mir(_FMT)),
        "overlap_spill_arrows",
    )
    arrows = _control_arrows(lir)
    assert arrows, "the branchy kernel must emit at least one control-transfer arrow"
    term_pcs = {lir.term_pc(block) for block in lir.blocks}
    bases = set(lir.block_base.values())
    bool_live = residence(lir)
    for arrow in arrows:
        assert arrow.src_cyc in term_pcs, f"arrow root {arrow.src_cyc} is not a terminator PC"
        assert arrow.dst_cyc in bases, f"arrow target {arrow.dst_cyc} is not a block base PC"
        if (
            arrow.cond is not None
        ):  # the branch reads its condition on its terminator row, so the register is live there
            assert arrow.src_cyc in bool_live[arrow.cond], "the condition register is dead at the arrow's root row"
