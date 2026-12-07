"""
Statement-tree utilities of the partial evaluator: the syntactic assigned-name scan feeding loop carries and
the state seed, origin re-chaining for inlined callees, and the residual statements, open and published.
"""

import dataclasses

from ..._errors import SourceLocation
from .._ir import *


def rechained(node: object, frames: tuple[CallFrame, ...]) -> object:
    """
    An inlined callee's tree with every origin carrying the frame chain, so residual nodes and rejections
    alike re-attribute; shape-generic over the frozen node dataclasses so IR growth needs no maintenance here.
    """
    if isinstance(node, Origin):
        return Origin(node.location, frames)
    if isinstance(node, SourceLocation):
        return node
    if isinstance(node, tuple):
        return tuple(rechained(item, frames) for item in node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return dataclasses.replace(
            node, **{field.name: rechained(getattr(node, field.name), frames) for field in dataclasses.fields(node)}
        )
    return node


@dataclasses.dataclass(slots=True)
class Assigned:
    """
    The syntactic rebinds, store roots, and attr-chain stores: the loop-carry over-approximation for
    residualization and the raw material of the assumed-state seed. Rebinds and stores are kept apart
    because a store mutates its root in place rather than rebinding it, so a non-aggregate store root is no
    carry at all -- the store step itself owns the precise rejection. Attr-chain stores keep the FIRST
    write per (root, chain) pair for the pinning diagnostic; the caller resolves roots (a method's receiver
    at seeding, the live bindings at loop residualization). Comprehension bodies bind only temps and their
    renamed targets never collide with user locals, so the uniform walk stays exact for names.
    """

    rebound: set[str] = dataclasses.field(default_factory=set)
    stored: set[str] = dataclasses.field(default_factory=set)
    attrs: dict[tuple[str, tuple[str, ...]], Origin] = dataclasses.field(default_factory=dict)


def assigned_names(stmts: tuple[Stmt, ...]) -> Assigned:
    found = Assigned()
    _collect(stmts, found)
    return found


def _collect(stmts: tuple[Stmt, ...], found: Assigned) -> None:
    for stmt in stmts:
        match stmt:
            case Assign(target=LocalBind(name=name)) | AugAssign(target=LocalBind(name=name)):
                found.rebound.add(name)
            case Unpack(targets=targets):
                found.rebound |= {target.name for target in targets if isinstance(target, LocalBind)}
            case Store(root=LocalRef(name=name)) | AugStore(root=LocalRef(name=name)):
                chain: list[str] = []
                for selector in stmt.path:
                    if not isinstance(selector, AttrSel):
                        break
                    chain.append(selector.name)
                if chain:
                    found.attrs.setdefault((name, tuple(chain)), stmt.origin)
                else:
                    found.stored.add(name)
            case If(then=then, orelse=orelse):
                _collect((*then, *orelse), found)
            case While(header=header, body=body):
                _collect((*header, *body), found)
            case For(target=target, body=body):
                if isinstance(target, LocalBind):
                    found.rebound.add(target.name)
                _collect(body, found)
            case _:
                pass


type Sink = list[Stmt | OpenIf | OpenWhile | OpenRegion]


@dataclasses.dataclass(slots=True)
class OpenIf:
    origin: Origin
    cond: Atom
    then: Sink
    orelse: Sink


@dataclasses.dataclass(slots=True)
class OpenWhile:
    origin: Origin
    phis: tuple[LoopPhi, ...]
    header: Sink
    cond: Atom
    body: Sink


@dataclasses.dataclass(slots=True)
class OpenRegion:
    origin: Origin
    label: int
    body: Sink


def publish(sink: Sink, kept_rows: list[bool]) -> Block:
    """
    The evaluator builds control flow open, because a path that exits receives its join temps and its terminator only
    where its lanes meet, long after the statements around it were appended.
    """
    body, live = _Sweep(kept_rows).block(sink, set(), frozenset())
    assert not live, "a residual temp is read before any assignment"
    return body


class _Sweep:
    """
    A reverse-liveness pass. A loop is never dropped, since its termination is observable, and an exit that nothing
    separates from its target always is, since falling there is the same edge.
    """

    def __init__(self, kept_rows: list[bool]) -> None:
        self._kept_rows = kept_rows
        self._live_at: dict[int, set[int]] = {}
        self._exited: set[int] = set()

    def block(self, sink: Sink, live: set[int], ends: frozenset[int]) -> tuple[Block, set[int]]:
        """`ends` names the targets that falling off the block's end reaches."""
        kept: list[Stmt] = []
        live = set(live)
        for item in reversed(sink):
            if kept:
                ends = frozenset()
            match item:
                case Assign(target=TempBind(index=index), value=value):
                    if index in live:
                        live.discard(index)
                        live |= reads(value)
                        kept.append(item)
                case OpenIf(origin=origin, cond=cond):
                    then, then_live = self.block(item.then, live, ends)
                    orelse, else_live = self.block(item.orelse, live, ends)
                    if then or orelse:  # dropped whole otherwise, so that the condition's producer can disappear too
                        live = then_live | else_live | reads(cond)
                        kept.append(If(origin, cond, then, orelse))
                case OpenRegion(origin=origin, label=label):
                    after = self._live_at[label] = live
                    body, live = self.block(item.body, after, ends | {label})
                    del self._live_at[label]
                    if label in self._exited:
                        kept.append(ResidualRegion(origin, label, tuple(sorted(after - live)), body))
                    else:
                        kept.extend(reversed(body))
                case OpenWhile(phis=phis, cond=cond):
                    body, around = self.block(item.body, set().union(*(reads(phi.back) for phi in phis)), frozenset())
                    header, live = self.block(item.header, live | around | reads(cond), frozenset())
                    live -= {phi.index for phi in phis}
                    live = live.union(*(reads(phi.entry) for phi in phis))
                    kept.append(ResidualWhile(item.origin, phis, header, cond, body))
                case SlotWrite(value=value):
                    live |= reads(value)
                    kept.append(item)
                case ResidualExit(label=label):
                    assert not kept, "an exit ends its path"
                    live = set(self._live_at[label])
                    if label not in ends:
                        self._exited.add(label)
                        kept.append(item)
                case ResidualReturn(origin=origin, values=values):
                    assert not kept, "a return ends its path"
                    row = tuple(atom for atom, keep in zip(values, self._kept_rows, strict=True) if keep)
                    live = set().union(*(reads(atom) for atom in row))
                    kept.append(ResidualReturn(origin, row))
                case _:
                    assert False, item
        return tuple(reversed(kept)), live


def reads(expr: Expr) -> set[int]:
    match expr:
        case TempRef(index=index):
            return {index}
        case IntrinsicCall(args=args):
            return {arg.index for arg in args if isinstance(arg, TempRef)}
        case SlotRead() | LocalRef() | Const():
            return set()
        case _:
            assert False, expr
