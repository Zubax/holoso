"""The register residence the report tints."""

from bisect import bisect_right

from ..._lir import (
    BoolOperand,
    BoolRegRef,
    Boundary,
    Branch,
    Lir,
    RegRef,
    ScheduledOp,
    WideOperand,
    install_landing,
    read_cycle,
    successor_blocks,
)

type _Reg = RegRef | BoolRegRef


def _residence_rows(defs: list[int], uses: list[int], boundary: int) -> set[int]:
    """
    Collapse a register's definition and use cycles into the set of cycles on which it holds a live value: each value
    resides from its landing through its last use STRICTLY before the next definition, the boundary at latest, plus the
    landing cycle itself even when the value is never read (it still occupies the register that cycle). The strict bound
    is the write-then-read register semantics the numerical model commits: a read on a later value's landing cycle reads
    that NEW value, so it belongs to the next definition's residence, not the previous one -- a read on a value's OWN
    landing (the common producer->consumer case, where the consumer reads on the producer's landing PC) still counts for
    that value. Shared by the wide- and boolean-bank liveness so both banks compute residence in exactly one place.
    """
    writes = sorted(defs)
    rows: set[int] = set()
    for i, start in enumerate(writes):
        nxt = writes[i + 1] if i + 1 < len(writes) else boundary + 1
        last = max((use for use in uses if start <= use < nxt), default=start)
        rows.update(range(start, last + 1))
    return rows


def _cfg_residence(
    lir: Lir,
    defs: dict[_Reg, list[int]],
    uses: dict[_Reg, list[int]],
    carried: set[_Reg],
) -> dict[_Reg, set[int]]:
    """
    Collapse the absolute def/use PCs into the rows each register holds a live value, computed PER BASIC BLOCK
    (where the PC stream is straight-line, so `_residence_rows` is exact) with backward register liveness carrying
    a value across block boundaries. This is path-aware where a single global timeline is not: a value live on two
    mutually-exclusive arms that rejoin at a merge stays resident on BOTH arms, instead of the later-addressed arm's
    landing truncating the earlier one. For a straight-line kernel (one block) it reduces to a single
    `_residence_rows` over the whole frame.

    `defs`/`uses` are absolute fetch PCs (the report grid's row axis); each falls inside exactly one block's
    `[base, term_pc]` range (the ranges tile the frame contiguously in layout order). Within a block a live-in
    register is given a pseudo-def at the block base (row 0 being the accept dwell, the entry's at row 1) and a
    live-out one a pseudo-use at the terminator PC, so the per-block `_residence_rows` extends the carried value
    across the whole block. A `carried` register (a slot committing its live-out before the boundary) is live out of
    an exit exactly when the next transaction reads it before writing it.
    """
    order = [block.index for block in lir.blocks]
    sorted_bases = [lir.block_base[i] for i in order]
    term_pc = {block.index: lir.term_pc(block) for block in lir.blocks}
    succ = {block.index: successor_blocks(block.terminator) for block in lir.blocks}
    exiting = {block.index for block in lir.blocks if lir.term_pc(block) in lir.exit_pcs}

    def block_of(pc: int) -> int:
        return order[bisect_right(sorted_bases, pc) - 1]

    block_defs: dict[int, dict[_Reg, list[int]]] = {block.index: {} for block in lir.blocks}
    block_uses: dict[int, dict[_Reg, list[int]]] = {block.index: {} for block in lir.blocks}
    for reg, pcs in defs.items():
        for pc in pcs:
            block_defs[block_of(pc)].setdefault(reg, []).append(pc)
    for reg, pcs in uses.items():
        for pc in pcs:
            block_uses[block_of(pc)].setdefault(reg, []).append(pc)

    # Per-block register liveness sets: `written` is defined in the block; `upward` is read STRICTLY before its
    # first def in the block, so it is needed at block entry (live-in). The strict `<` matters: a read on the
    # landing cycle of its own def reads the just-committed value (the model lands the write, then reads, at that
    # PC), not a live-in -- a same-PC def+use (e.g. an output tap or branch condition read on the cycle it lands)
    # must NOT be treated as live-in, or its residence would be painted spuriously back to the block entry.
    written: dict[int, set[_Reg]] = {}
    upward: dict[int, set[_Reg]] = {}
    for index in block_defs:
        ds, us = block_defs[index], block_uses[index]
        written[index] = set(ds)
        upward[index] = {reg for reg, reads in us.items() if reg not in ds or min(reads) < min(ds[reg])}
    live_in: dict[int, set[_Reg]] = {index: set() for index in block_defs}
    live_out: dict[int, set[_Reg]] = {index: set() for index in block_defs}
    changed = True
    while changed:  # backward dataflow over the block CFG; converges (monotone over a finite lattice)
        changed = False
        for index in reversed(order):
            out: set[_Reg] = set().union(*(live_in[s] for s in succ[index]), set())
            if index in exiting:
                out |= live_in[lir.entry] & carried
            new_in = upward[index] | (out - written[index])
            if out != live_out[index] or new_in != live_in[index]:
                live_out[index], live_in[index] = out, new_in
                changed = True

    rows: dict[_Reg, set[int]] = {}
    for index in block_defs:
        base, boundary = lir.block_base[index], term_pc[index]
        active = written[index] | upward[index] | live_in[index] | live_out[index]
        for reg in active:
            d = block_defs[index].get(reg, []) + ([max(base, 1)] if reg in live_in[index] else [])
            u = block_uses[index].get(reg, []) + ([boundary] if reg in live_out[index] else [])
            resident = _residence_rows(d, u, boundary)
            if resident:
                rows.setdefault(reg, set()).update(resident)
    return rows


def residence(lir: Lir) -> dict[_Reg, set[int]]:
    """
    Map each register of both banks to the fetch PCs on which it holds a live value: from a value's landing through
    its last read, by static register liveness over the CFG paths. It equals the numerical model's residence
    wherever every CFG path can execute, and over-tints (never under-tints) where branches correlate within or
    across transactions.

    Timing comes from the shared helpers the model uses: an input lands on PC 1, a result at every PC
    `write_landing_pcs` places it, a pc-gated install one PC after its fire step, an operand read at
    `read_cycle`, an output tap and a boundary install's source at every exit PC, a branch condition at its
    terminator PC. A slot's old value is live from PC 1 only while something reads it, and a slot committing its new
    value before the boundary carries it to the exit only while the next transaction reads it. A boundary install
    writes on the accepted-output edge, after every read on the exit PC, so its live-out occupies that PC alone.
    """
    exit_pcs = lir.exit_pcs
    defs: dict[_Reg, list[int]] = {}
    uses: dict[_Reg, list[int]] = {}
    boundary_installed: list[_Reg] = []
    carried: set[_Reg] = set()

    def read(operand: WideOperand | BoolOperand, pcs: list[int]) -> None:
        if isinstance(operand.source, (RegRef, BoolRegRef)):
            uses.setdefault(operand.source, []).extend(pcs)

    for load in lir.inputs:
        defs.setdefault(load.dst, []).append(1)
    for wire in lir.outputs:
        read(wire.tap, exit_pcs)
    for slot in lir.state_slots:
        if isinstance(slot.install, Boundary):
            boundary_installed.append(slot.reg)
            read(slot.live_out, exit_pcs)
        else:
            carried.add(slot.reg)
    for block in lir.blocks:
        base_pc = lir.block_base[block.index]
        for copy in block.copies:
            step = base_pc + copy.fire_step(lir.fetch_lag)
            defs.setdefault(copy.dst, []).append(install_landing(step))
            read(copy.source, [step])
        ops: list[ScheduledOp] = [*block.ops, *block.inline_ops]
        for op in ops:
            for write in op.writes:
                defs.setdefault(write.dst, []).extend(lir.write_landing_pcs(block, op))
            for operand in op.operands:
                read(operand, [read_cycle(base_pc + op.issue_cycle, lir.fetch_lag)])
        if isinstance(block.terminator, Branch):
            uses.setdefault(block.terminator.cond, []).append(lir.term_pc(block))
    rows = _cfg_residence(lir, defs, uses, carried)
    for reg in boundary_installed:
        rows.setdefault(reg, set()).update(exit_pcs)
    return rows
