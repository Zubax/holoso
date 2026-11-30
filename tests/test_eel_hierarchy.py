"""
Hierarchical state: kernel objects composing stateful sub-components, helper/inherited methods writing their
receiver, and the provenance rules that keep mid-statement state mutation CPython-consistent.
"""

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np

import holoso
from holoso._eel import lower
from ._eeloracle import InputRow, assert_hir_matches_reference
from ._modelref import DEFAULT_UNROLL_MAX_TRIPS
from . import _options as lean

_OPTIONS = holoso.Options(
    operator=holoso.OperatorOptions(
        fadd=lean.fadd(),
        fmul=lean.fmul(),
        fdivsqrt=lean.fdivsqrt(),
        fmul_ilog2=lean.fmul_ilog2(),
        fcmp=lean.fcmp(),
    ),
    ffmt=holoso.FloatFormat(wexp=8, wman=36),
    wmultiplier=18,
)


def _oracle(target: Callable[..., object], vectors: Sequence[InputRow]) -> None:
    label = str(getattr(target, "__qualname__", target))
    compared = assert_hir_matches_reference(lower(target, DEFAULT_UNROLL_MAX_TRIPS).hir, target, vectors, label=label)
    assert compared == len(vectors)


class _Lpf:
    def __init__(self, *, alpha: float) -> None:
        self.alpha = alpha
        self.y = 0.0
        self._first = True

    def __call__(self, x: float) -> float:
        if self._first:
            self._first = False
            self.y = x
        else:
            self.y += self.alpha * (x - self.y)
        return self.y


class _Hpf:
    def __init__(self) -> None:
        self.lpf = _Lpf(alpha=2.0**-4)

    def step(self, x: float) -> float:
        return x - self.lpf(x)


def test_a_component_call_compiles_with_nested_slots_and_ports() -> None:
    _oracle(_Hpf().step, [{"x": v} for v in (1.0, 1.0, 5.0, 0.0, -2.0, 3.0)])
    result = holoso.synthesize(_Hpf().step, _OPTIONS)
    assert [port.name for port in result.output_ports] == ["out_0", "state_lpf_y"]


@dataclasses.dataclass(frozen=True)
class _FrozenHolder:
    lpf: _Lpf

    def step(self, x: float) -> float:
        return x - self.lpf(x)


def test_a_frozen_holder_steps_the_component_it_holds() -> None:
    # A frozen class overrides its own `__setattr__` and `__delattr__`; storing into the component runs neither.
    _oracle(_FrozenHolder(_Lpf(alpha=0.25)).step, [{"x": v} for v in (1.0, 5.0, -2.0)])


class _TwoStage:
    def __init__(self) -> None:
        self.a = _Lpf(alpha=0.5)
        self.b = _Lpf(alpha=0.25)

    def step(self, x: float) -> float:
        return self.b(self.a(x))


def test_two_instances_of_one_component_class_hold_disjoint_slots() -> None:
    _oracle(_TwoStage().step, [{"x": v} for v in (1.0, 3.0, -2.0, 0.5)])


class _HelperWrites:
    def __init__(self) -> None:
        self.total = 0.0

    def _add(self, x: float) -> float:
        self.total = self.total + x
        return self.total

    def step(self, x: float) -> float:
        return self._add(x) * 2.0


class _Accumulator:
    def __init__(self) -> None:
        self.acc = 0.0

    def tick(self, x: float) -> float:
        self.acc = self.acc + x
        return self.acc


class _InheritsAccumulator(_Accumulator):
    def step(self, x: float) -> float:
        return self.tick(x) * 2.0


def test_helper_and_inherited_methods_write_receiver_state() -> None:
    _oracle(_HelperWrites().step, [{"x": v} for v in (1.0, 2.0, 3.5)])
    _oracle(_InheritsAccumulator().step, [{"x": v} for v in (1.0, 1.0, -0.5)])


class _DivergentLanes:
    def __init__(self) -> None:
        self.y = 0.0

    def _helper(self, c: bool, x: float) -> float:
        if c:
            self.y = x
            return 1.0
        self.y = -x
        return 2.0

    def step(self, c: bool, x: float) -> float:
        t = self._helper(c, x)
        return self.y + t


def test_divergent_state_across_helper_return_lanes_joins() -> None:
    _oracle(_DivergentLanes().step, [{"c": True, "x": 3.0}, {"c": False, "x": 3.0}, {"c": True, "x": -1.0}])


class _Child:
    def __init__(self, parent: object) -> None:
        self.parent = parent
        self.gain = 2.0

    def apply(self, x: float) -> float:
        self.parent.total = self.parent.total + x * self.gain  # type: ignore[attr-defined]
        return self.parent.total  # type: ignore[attr-defined,no-any-return]


class _ParentBackRef:
    def __init__(self) -> None:
        self.total = 0.0
        self.child = _Child(self)

    def step(self, x: float) -> float:
        return self.child.apply(x)


def test_a_parent_back_reference_write_names_the_canonical_slot() -> None:
    _oracle(_ParentBackRef().step, [{"x": 1.0}, {"x": 2.0}])
    result = holoso.synthesize(_ParentBackRef().step, _OPTIONS)
    assert [port.name for port in result.output_ports] == ["state_total"]


class _Cell:
    def __init__(self) -> None:
        self.y = 0.0

    def bump(self, x: float) -> float:
        self.y = self.y + x
        return self.y


class _UnreadSlotAlias:
    # The slot holds the stateful component too, but the kernel never reads it, so it is no path the kernel takes.
    __slots__ = ("cell_alias", "__dict__")

    def __init__(self) -> None:
        self.cell = _Cell()
        self.cell_alias = self.cell

    def step(self, x: float) -> float:
        return self.cell.bump(x)


class _SlottedHelper:
    # No instance dict, so not a component: a slot of it is no more a path than a container's item.
    __slots__ = ("owner", "scale")

    def __init__(self, owner: object) -> None:
        self.owner = owner
        self.scale = 3.0


class _RootBehindAHelper:
    def __init__(self) -> None:
        self.gain = 2.0
        self.acc = 0.0
        self.helper = _SlottedHelper(self)

    def step(self, x: float) -> float:
        self.acc = self.acc + self.helper.owner.gain * self.helper.scale * x  # type: ignore[attr-defined]
        return self.acc


class _StageBehindAHelper:
    def __init__(self) -> None:
        self.gain = 2.0
        self.total = 0.0
        self.helper = _SlottedHelper(self)

    def bump(self, x: float) -> float:
        self.total = self.total + self.helper.owner.gain * x  # type: ignore[attr-defined]
        return self.total


class _ChainOfStages:
    def __init__(self) -> None:
        self.stage = _StageBehindAHelper()

    def step(self, x: float) -> float:
        return self.stage.bump(x)


def test_a_helper_slot_pointing_back_at_its_owner_reads_the_owner() -> None:
    for target in (_RootBehindAHelper().step, _ChainOfStages().step):
        _oracle(target, [{"x": 1.5}, {"x": -0.25}, {"x": 2.0}])


def test_a_slot_alias_the_kernel_never_reads_is_no_second_path() -> None:
    _oracle(_UnreadSlotAlias().step, [{"x": 1.0}, {"x": 2.5}])


def _free_bump(cell: _Cell, x: float) -> float:
    cell.y = cell.y + x  # the path is seeded by _Cell.bump, so identity routing admits this spelling too
    return cell.y


class _FreeFunctionWrite:
    def __init__(self) -> None:
        self.cell = _Cell()

    def step(self, x: float) -> float:
        return _free_bump(self.cell, x)


class _LocalAliasWrite:
    def __init__(self) -> None:
        self.cell = _Cell()

    def step(self, x: float) -> float:
        handle = self.cell
        handle.y = handle.y + x
        return handle.y


def test_seeded_paths_admit_writes_through_any_spelling() -> None:
    _oracle(_FreeFunctionWrite().step, [{"x": 1.0}, {"x": 2.0}])
    _oracle(_LocalAliasWrite().step, [{"x": 1.0}, {"x": 2.0}])


class _HostUtility:
    def __init__(self) -> None:
        self.y = 0.0
        self.callback = None

    def detach(self) -> None:
        self.callback = None
        self.history: list[float] = []

    def step(self, x: float) -> float:
        self.y = self.y + x
        return self.y


def test_poisoned_paths_convict_only_when_reached() -> None:
    _oracle(_HostUtility().step, [{"x": 1.0}, {"x": 2.0}])


class _DeadArmPoisonedWrite:
    def __init__(self) -> None:
        self.y = 0.0
        self.mode = "fast"  # unrepresentable reset; the only write to it lies on a statically dead arm

    def step(self, x: float) -> float:
        if False:
            self.mode = 1.0
        self.y = self.y + x
        return self.y


def test_a_statically_pruned_write_to_a_poisoned_path_is_accepted() -> None:
    # The eager reset conviction moved to the reached write, so the pruned arm costs nothing. (A literal
    # `None` on the arm is different: the desugar whitelist rejects it, dead code enjoying no exemption.)
    _oracle(_DeadArmPoisonedWrite().step, [{"x": 1.0}, {"x": 2.0}])


class _TrimmedNested:
    def __init__(self) -> None:
        self.cell = _Cell()  # _Cell.bump seeds cell.y, but nothing here reaches it: the trim frees the slot
        self.cell.y = 2.0

    def step(self, x: float) -> float:
        return self.cell.y + x


def test_an_unreached_nested_write_trims_and_the_read_folds_frozen() -> None:
    result = holoso.synthesize(_TrimmedNested().step, _OPTIONS)
    assert [port.name for port in result.output_ports] == ["out_0"]
    model = result.numerical_model.elaborate()
    assert [[float(v) for v in model.run(x)] for x in (3.0, -0.5)] == [[5.0], [1.5]]


class _AugBase:
    def __init__(self) -> None:
        self.x = 1.0

    def _bump(self) -> float:
        self.x = 5.0
        return 2.0


class _AugHoisted(_AugBase):
    def step(self, v: float) -> float:
        t = self._bump()
        self.x += t
        return self.x


class _AugNonStateTarget:
    def __init__(self) -> None:
        self.gain = 1.0

    def _next(self) -> float:
        self.gain = self.gain * 2.0
        return self.gain

    def step(self, x: float) -> float:
        buf = np.array([x, x])
        buf[0] += self._next()  # a local tree is unreachable by state writes: no refusal
        return float(buf[0] + buf[1])


def test_augmented_store_benign_spellings_compile() -> None:
    _oracle(_AugHoisted().step, [{"v": 0.0}, {"v": 1.0}])
    _oracle(_AugNonStateTarget().step, [{"x": 1.5}, {"x": -2.0}])


class _RebindOnly:
    def __init__(self) -> None:
        self.arr = np.array([1.0, 2.0])

    def _swap(self, x: float) -> int:
        self.arr = np.array([x, x + 1.0])  # a rebind: Python's old handles keep the old object, and so do ours
        return 0

    def step(self, x: float) -> float:
        return float(self.arr[self._swap(x)])


class _FreshHandle:
    def __init__(self) -> None:
        self.arr = np.array([1.0, 2.0])

    def _poke(self, x: float) -> int:
        self.arr[0] = x
        return 0

    def step(self, x: float) -> float:
        i = self._poke(x)
        return float(self.arr[i])


def test_state_handles_across_mutating_calls() -> None:
    _oracle(_RebindOnly().step, [{"x": 7.0}, {"x": -1.0}])
    _oracle(_FreshHandle().step, [{"x": 7.0}, {"x": -1.0}])


class _LoopCalls:
    def __init__(self) -> None:
        self.total = 0.0

    def _add(self, x: float) -> float:
        self.total = self.total + x
        return self.total

    def step(self, n: int, x: float) -> float:
        i = 0
        while i < n:
            _ = self._add(x)
            i = i + 1
        return self.total


class _LoopNestedSpelling:
    def __init__(self) -> None:
        self.cell = _Cell()

    def step(self, n: int, x: float) -> float:
        i = 0
        while i < n:
            self.cell.y = self.cell.y + x
            i = i + 1
        return self.cell.y


class _HeaderWrites:
    def __init__(self) -> None:
        self.count = 0

    def _tick(self, limit: int) -> bool:
        self.count = self.count + 1
        return self.count < limit

    def step(self, limit: int) -> int:
        while self._tick(limit):
            pass
        return self.count


def test_state_writes_reached_inside_residual_loops_are_carried() -> None:
    _oracle(_LoopCalls().step, [{"n": 3, "x": 2.0}, {"n": 0, "x": 5.0}, {"n": 2, "x": -1.0}])
    _oracle(_LoopNestedSpelling().step, [{"n": 3, "x": 2.0}, {"n": 1, "x": 0.5}])
    _oracle(_HeaderWrites().step, [{"limit": 4}, {"limit": 1}])


class _CrossingReturn:
    """
    A helper whose return sites straddle its own residual loop while writing state: the frame rows must
    carry the state live-outs, not only the result.
    """

    def __init__(self) -> None:
        self.y = 0.0

    def _search(self, n: int, x: float) -> float:
        i = 0
        while i < n:
            if x > 2.0:
                self.y = x
                return x * 10.0
            i = i + 1
        self.y = -x
        return 0.0

    def step(self, n: int, x: float) -> float:
        t = self._search(n, x)
        return self.y + t


def test_a_return_crossing_the_helpers_loop_carries_state_rows() -> None:
    _oracle(_CrossingReturn().step, [{"n": 3, "x": 5.0}, {"n": 3, "x": 1.0}, {"n": 0, "x": 9.0}])


def test_the_stateful_residual_loop_schedule_is_frozen() -> None:
    # No catalogued example combines persistent state with a residual back edge, so this directed row guards the
    # lean carry design (an untouched slot must not grow phis) permanently.
    result = holoso.synthesize(_LoopCalls().step, _OPTIONS, name="loop_calls")
    assert result.latency == (7, None), result.latency


class _NestedPromotion:
    def __init__(self) -> None:
        self.cell = _IntCell()

    def step(self, x: float) -> float:
        self.cell.n = self.cell.n + x
        return self.cell.n


class _IntCell:
    def __init__(self) -> None:
        self.n: float = 0  # the reset VALUE is an int, so the slot starts INT and promotes when it meets a float


def test_a_nested_int_leaf_promotes_to_float() -> None:
    _oracle(_NestedPromotion().step, [{"x": 0.5}, {"x": 1.25}])


class _ReturnsNestedLiveOut:
    def __init__(self) -> None:
        self.cell = _Cell()

    def step(self, x: float) -> float:
        return self.cell.bump(x)


def test_a_returned_nested_live_out_elides_into_its_state_port() -> None:
    result = holoso.synthesize(_ReturnsNestedLiveOut().step, _OPTIONS)
    assert [port.name for port in result.output_ports] == ["state_cell_y"]


class _StaticCallable:
    @staticmethod
    def __call__(ignored: float, x: float = 10.0) -> float:
        return x


class _CallsStaticCallable:
    def __init__(self) -> None:
        self.child = _StaticCallable()

    def step(self, x: float) -> float:
        return self.child(x)


def test_a_staticmethod_dunder_call_receives_no_instance() -> None:
    # CPython's descriptor protocol calls a staticmethod __call__ without the instance, so `x` lands in
    # `ignored` and the default answers -- the inline must bind identically.
    _oracle(_CallsStaticCallable().step, [{"x": 3.0}, {"x": -2.0}])


class _VoidHelpers:
    def __init__(self) -> None:
        self.y = 0.0
        self.count = 0

    def reset(self) -> None:
        self.y = 0.0
        self.count = 0

    def push(self, x: float) -> None:
        self.y = self.y + x
        self.count = self.count + 1

    def step(self, x: float, clear: bool) -> float:
        if clear:
            self.reset()
        self.push(x)
        _ = self.push(x)  # type: ignore[func-returns-value]  # the bound None is judged only at use
        return self.y


def test_void_state_writing_helpers_are_callable_statements() -> None:
    _oracle(
        _VoidHelpers().step,
        [{"x": 1.0, "clear": False}, {"x": 2.0, "clear": False}, {"x": 5.0, "clear": True}, {"x": 1.5, "clear": False}],
    )


class _VoidKernel:
    def __init__(self) -> None:
        self.y = 0.0

    def _set(self, x: float) -> None:
        self.y = x

    def step(self, x: float) -> None:
        return self._set(x)


def test_a_none_kernel_may_tail_call_a_void_helper() -> None:
    # `return self._set(x)` in a `-> None` kernel is Python's idiomatic void tail call.
    result = holoso.synthesize(_VoidKernel().step, _OPTIONS)
    assert [port.name for port in result.output_ports] == ["state_y"]
    _oracle(_VoidKernel().step, [{"x": 2.0}, {"x": -1.0}])


# ---------------------------------------------------------------------- attributes held in slots


class _SlottedReceiver:
    __slots__ = ("gain", "bias")

    def __init__(self) -> None:
        self.gain = 3.0
        self.bias = 0.25

    def helper(self, x: float) -> float:
        return self.gain * x

    def step(self, x: float) -> float:
        return self.helper(x) + self.bias


def test_a_slotted_receiver_reads_its_slots_as_frozen_attributes() -> None:
    # The oracle walks vars(), which a __dict__-less receiver lacks, so this one goes through the public model.
    sim = holoso.synthesize(_SlottedReceiver().step, _OPTIONS, name="kernel").numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == ["out_0"]
    for x in (2.0, -1.5):
        (got,) = sim.run(x)
        assert float(got) == _SlottedReceiver().step(x)


class _Leaf:
    def __init__(self) -> None:
        self.total = 0.0
        self.k = 2.0

    def bump(self, x: float) -> float:
        self.total = self.total + self.k * x
        return self.total


class _SlotHeldLeaf:
    __slots__ = ("leaf", "__dict__")

    def __init__(self) -> None:
        self.leaf = _Leaf()
        self.acc = 0.0

    def step(self, x: float) -> float:
        self.acc = self.acc + self.leaf.k * x
        return self.acc


def test_a_component_held_only_in_a_slot_is_read_as_captured() -> None:
    _oracle(_SlotHeldLeaf().step, [{"x": 2.0}, {"x": -1.5}, {"x": 0.5}])
