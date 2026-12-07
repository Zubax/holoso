"""
Sublayer 3: residual Eel -> HIR. Every semantic decision was the partial evaluator's: operations
arrive as `IntrinsicCall` nodes carrying their HIR operator, every assignment is typed, and control is
structured: branches, data-dependent loops with their carried phis, and the exits that leave a region early. The
emitter keeps one environment of binding -> value id, forks it per branch arm, and at the join keeps the intersection,
phi-ing entries whose ids differ -- names bound on one side only were already dropped (and any later read rejected) by
the partial evaluator's definite-assignment rule. Parameters become input ports in declaration order whether read or
not: the module interface mirrors the signature.

Where all of a branch leaves, its paths to one region's end meet two at a time, nested as their branches are in the
source, for if-conversion collapses only a branch whose arms meet alone; the merges it cannot use hold nothing but phis,
and merge threading folds them into one. An arm that has nothing but copies left to do on its way counts as leaving,
and so does a region.

Every `ResidualReturn` is one return SITE: an arm that returns simply never jumps to its local join. All
sites, a lone one included, meet in a single exit block -- one phi per output row and per slot leaf where the sites
disagree -- so `Ret` stays the sole function exit and each `StateSlot.live_out` is the value at that exit; HIR fusion
folds a lone site's jump to it. The phi types agree across sites because the partial evaluator conformed every site
against the one annotation-fixed table.
"""

from dataclasses import dataclass

from ..._hir import BoolType, Const as HirConst, FloatType, Hir, HirBuilder, IntType, make_const
from ..._hir import Operator, Type
from .._ir import *
from .._names import hardware_name, port_name, public_slot, slot_name, state_port_name

_TYPES: dict[ScalarType, Type] = {
    ScalarType.BOOL: BoolType(),
    ScalarType.INT: IntType(),
    ScalarType.FLOAT: FloatType(),
}

type _Env = dict[str | int, int]


type _Path = tuple[int, tuple[int, ...]]
"""A block yet to jump to where it leads, and the values it brings there."""

type _Left = dict[int, list[_Path]]
"""The paths that left for the end of each region, by its label."""


@dataclass(frozen=True, slots=True)
class _End:
    """A region's own end, where every path that leaves for it brings the region's results."""

    results: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Passed:
    """A region with no end of its own: what closes the block behind it, and where falling off that block leads."""

    rest: tuple[Stmt, ...]
    onto: int | None


@dataclass(frozen=True, slots=True)
class _Emit:
    builder: HirBuilder
    fn: EelFunction
    sites: list[_Path]
    regions: dict[int, _End | _Passed]
    """Where each open region's exits lead, by its label."""


def emit(fn: EelFunction) -> Hir:
    builder = HirBuilder()
    builder.position_at(builder.block())
    env: _Env = {}
    for param in fn.params:
        assert param.stype is not None
        env[param.name] = builder.input(hardware_name(param.name), _TYPES[param.stype])
    sites: list[_Path] = []
    falls, left = _block(_Emit(builder, fn, sites, {}), fn.body, env, None)
    assert not falls and not left, "the residual body ends in a return site on every path"
    _, values = _merge_paths(builder, sites, builder.block())
    _finish(builder, fn, values)
    return builder.finish()


def _key_order(key: str | int) -> tuple[bool, str]:
    return isinstance(key, str), str(key)


def _merge_paths(builder: HirBuilder, paths: list[_Path], merge: int) -> _Path:
    """One phi per value the paths bring differently, none where they agree; the partial evaluator fixed the types."""
    preds, rows = zip(*paths, strict=True)
    for pred in preds:
        builder.position_at(pred)
        builder.jump(merge)
    builder.position_at(merge)
    values: list[int] = []
    for first, *rest in zip(*rows, strict=True):
        if all(value == first for value in rest):
            values.append(first)
        else:
            stype = builder.type_of(first)
            assert all(builder.type_of(value) == stype for value in rest)
            values.append(builder.phi(stype, list(zip(preds, (first, *rest), strict=True))))
    return merge, tuple(values)


def _finish(builder: HirBuilder, fn: EelFunction, values: tuple[int, ...]) -> None:
    outputs, slots = values[: len(fn.outputs)], values[len(fn.outputs) :]
    for decl, value_id in zip(fn.outputs, outputs, strict=True):
        assert builder.type_of(value_id) == _TYPES[decl.stype]
        builder.output(port_name(decl.path), value_id)
    for slot, live_out in zip(fn.slots, slots, strict=True):
        name = slot_name(slot.slot)
        assert builder.type_of(live_out) == _TYPES[slot.stype]
        builder.state_slot(name, _reset(slot), live_out)
        if public_slot(slot.slot):
            builder.output(state_port_name(slot.slot), live_out)
    builder.ret()


def _reset(slot: SlotDecl) -> HirConst:
    const = make_const(slot.reset)
    assert const.type == _TYPES[slot.stype]
    return const


def _block(em: _Emit, stmts: tuple[Stmt, ...], env: _Env, onto: int | None) -> tuple[bool, _Left]:
    """Whether control falls off the end, and the paths that left before."""
    builder = em.builder
    pending_slots: dict[str, int] = {}
    left: _Left = {}
    closing = _closing(stmts, onto)
    for position, stmt in enumerate(stmts):
        match stmt:
            case Assign(target=TempBind(index=index), value=value, stype=stype):
                assert stype is not None
                env[index] = _value(builder, value, env, stype)
            case If(cond=cond, then=then, orelse=orelse):
                if position + 1 < closing:
                    falls, more = _branch(em, cond, then, orelse, env, None)
                else:
                    # Each arm leaves by itself, so that a path out of its middle meets its end before the other arm.
                    rest = stmts[position + 1 :]
                    then, orelse = (arm if _ends(arm) else (*arm, *rest) for arm in (then, orelse))
                    falls, more = _branch(em, cond, then, orelse, env, onto)
                _gather(left, more)
                if not falls:
                    return False, left
            case ResidualWhile():
                _gather(left, _loop(em, stmt, env))
            case SlotWrite(slot=slot, value=value):
                pending_slots[slot_name(slot)] = _atom(builder, value, env)
            case ResidualReturn(values=values):
                assert set(pending_slots) == {slot_name(slot.slot) for slot in em.fn.slots}
                outputs = tuple(_atom(builder, atom, env) for atom in values)
                slots = tuple(pending_slots[slot_name(slot.slot)] for slot in em.fn.slots)
                em.sites.append((builder.current_block, (*outputs, *slots)))
                return False, left
            case ResidualRegion():
                if position + 1 < closing:
                    _gather(left, _region(em, stmt, env))
                else:
                    # Its paths go straight to where the block leads, and meet those that left for it directly.
                    em.regions[stmt.label] = _Passed(stmts[position + 1 :], onto)
                    falls, more = _block(em, stmt.body, env, stmt.label)
                    assert not falls
                    del em.regions[stmt.label]
                    _gather(left, more)
                    return False, left
            case ResidualExit(label=label):
                assert not pending_slots
                _gather(left, _arrive(em, label, env))
                return False, left
            case _:
                assert False, stmt
    assert not pending_slots, "slot commits immediately precede their return site"
    if onto is None:
        return True, left
    _gather(left, _arrive(em, onto, env))
    return False, left


def _arrive(em: _Emit, label: int, env: _Env) -> _Left:
    match em.regions[label]:
        case _End(results=results):
            return {label: [(em.builder.current_block, tuple(env[index] for index in results))]}
        case _Passed(rest=rest, onto=onto):
            falls, left = _block(em, rest, env, onto)
            assert not falls
            return left


def _ends(stmts: tuple[Stmt, ...]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ResidualExit, ResidualReturn))


def _closing(stmts: tuple[Stmt, ...], onto: int | None) -> int:
    position = len(stmts)
    if stmts and isinstance(stmts[-1], ResidualExit):
        position -= 1
    elif onto is None:
        return position + 1
    while (
        position
        and isinstance(last := stmts[position - 1], Assign)
        and isinstance(last.value, (TempRef, LocalRef, Const))
    ):
        position -= 1
    return position


def _gather(left: _Left, more: _Left) -> None:
    for label, paths in more.items():
        left.setdefault(label, []).extend(paths)


def _branch(
    em: _Emit, cond: Atom, then: tuple[Stmt, ...], orelse: tuple[Stmt, ...], env: _Env, onto: int | None
) -> tuple[bool, _Left]:
    builder = em.builder
    then_block = builder.block()
    else_block = builder.block()
    builder.branch(_atom(builder, cond, env), then_block, else_block)
    left: _Left = {}
    inner: _Left = {}
    falling: list[tuple[int, _Env]] = []
    for block, body in ((then_block, then), (else_block, orelse)):
        builder.position_at(block)
        arm_env = dict(env)
        falls, arm_left = _block(em, body, arm_env, onto)
        if falls:
            falling.append((builder.current_block, arm_env))
            _gather(inner, arm_left)
        else:
            _gather(left, _as_one(builder, arm_left))
    # What follows continues the arm that falls, so the paths out of that arm are the inner ones whichever arm it is.
    _gather(left, inner)
    if not falling:
        return False, _as_one(builder, left)
    env.clear()
    if len(falling) == 1:
        ((block, arm_env),) = falling
        builder.position_at(block)
        env.update(arm_env)
        return True, left
    (_, then_env), (_, else_env) = falling
    keys = sorted(then_env.keys() & else_env.keys(), key=_key_order)
    paths = [(block, tuple(arm[key] for key in keys)) for block, arm in falling]
    _, values = _merge_paths(builder, paths, builder.block())
    env.update(zip(keys, values, strict=True))
    return True, left


def _as_one(builder: HirBuilder, left: _Left) -> _Left:
    return {label: [_together(builder, paths)] for label, paths in left.items()}


def _together(builder: HirBuilder, paths: list[_Path]) -> _Path:
    """Last two first: what a path left early lies in the other arm of its branch."""
    path = paths[-1]
    for other in reversed(paths[:-1]):
        path = _merge_paths(builder, [other, path], builder.block())
    return path


def _region(em: _Emit, stmt: ResidualRegion, env: _Env) -> _Left:
    em.regions[stmt.label] = _End(stmt.results)
    falls, left = _block(em, stmt.body, dict(env), stmt.label)
    assert not falls
    del em.regions[stmt.label]
    block, values = _together(em.builder, left.pop(stmt.label))
    em.builder.position_at(block)
    env.update(zip(stmt.results, values, strict=True))
    return left


def _loop(em: _Emit, stmt: ResidualWhile, env: _Env) -> _Left:
    builder = em.builder
    entry_ids = [_atom(builder, phi.entry, env) for phi in stmt.phis]
    pre_exit = builder.current_block
    loop_entry = builder.block()
    builder.jump(loop_entry)
    builder.position_at(loop_entry)
    phi_ids: list[int] = []
    for phi, entry_id in zip(stmt.phis, entry_ids, strict=True):
        phi_id = builder.phi(_TYPES[phi.stype], [(pre_exit, entry_id)])
        env[phi.index] = phi_id
        phi_ids.append(phi_id)
    falls, left = _block(em, stmt.header, env, None)
    assert falls and not left, "a residual loop header holds no exit"
    body_block = builder.block()
    exit_block = builder.block()
    builder.branch(_atom(builder, stmt.cond, env), body_block, exit_block)

    builder.position_at(body_block)
    body_env = dict(env)
    falls, left = _block(em, stmt.body, body_env, None)
    assert falls, "a body that never reaches its end has no back edge"
    latch = builder.current_block
    for phi, phi_id, entry_id in zip(stmt.phis, phi_ids, entry_ids, strict=True):
        builder.set_phi_arms(phi_id, [(pre_exit, entry_id), (latch, _atom(builder, phi.back, body_env))])
    builder.jump(loop_entry)
    builder.position_at(exit_block)
    return left


def _value(builder: HirBuilder, value: Expr, env: _Env, stype: ScalarType) -> int:
    match value:
        case IntrinsicCall(operator=operator, args=args):
            assert isinstance(operator, Operator)
            value_id = builder.operation(operator, [_atom(builder, arg, env) for arg in args])
        case SlotRead(slot=slot):
            value_id = builder.state_read(slot_name(slot), _TYPES[stype])
        case TempRef() | LocalRef() | Const():
            value_id = _atom(builder, value, env)
        case _:
            assert False, value
    assert builder.type_of(value_id) == _TYPES[stype]
    return value_id


def _atom(builder: HirBuilder, atom: Atom, env: _Env) -> int:
    match atom:
        case TempRef(index=index):
            return env[index]
        case LocalRef(name=name):
            return env[name]
        case Const(value=value):
            return builder.const_node(make_const(value))
