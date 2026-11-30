"""
Frozen-record support: record parameters decomposing to field-path ports, in-kernel structural construction,
record returns flattening to field-path outputs, joins, casts through the class's own methods, and arrays beside
records. Behavior is checked black-box through the public API against the same kernel running under CPython.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pytest
from jaxtyping import Float64

import holoso
from holoso import FloatFormat, UnsupportedConstruct

from ._modelref import default_options
from . import _options as lean

_FMT = FloatFormat(11, 52)


@dataclass(frozen=True)
class Kinematics:
    pos: float
    vel: float
    accel: float


@dataclass(frozen=True, slots=True)
class Decision:
    switch: tuple[bool, bool, bool]
    balance: Float64[np.ndarray, "3 1"]
    score: float = 0.0


@dataclass(frozen=True)
class Word:
    raw: int
    frac = 4
    override: ClassVar[int | None] = None

    @property
    def si(self) -> float:
        return self.raw * 2.0**-self.frac

    @property
    def doubled(self) -> "Word":
        return Word(self.raw * 2 if self.override is None else self.override)


@dataclass(frozen=True)
class Nested:
    kin: Kinematics
    weight: float


@dataclass(frozen=True)
class Siblings:
    left: Kinematics
    right: Kinematics


def _synth(fn: Callable[..., object]) -> holoso.SynthesisResult:
    return holoso.synthesize(fn, default_options(_FMT), name="kernel")


def test_record_parameter_decomposes_to_field_ports() -> None:
    def kernel(kin: Kinematics, gain: float) -> float:
        return kin.pos * gain + kin.vel - kin.accel

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["kin_pos", "kin_vel", "kin_accel", "gain"]
    for args in ((2.0, -1.5, 0.25, 3.0), (0.0, 1.0, -1.0, 0.5)):
        (got,) = sim.run(*args)
        assert float(got) == kernel(Kinematics(*args[:3]), args[3])


def test_record_return_flattens_to_field_ports() -> None:
    def kernel(kin: Kinematics, gain: float) -> Decision:
        drive = kin.pos * gain + kin.vel
        flags = (drive > 0.0, kin.vel > 0.0, False)
        return Decision(switch=flags, balance=np.array([[drive], [kin.accel], [0.0]]))

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == [
        "out_switch_0",
        "out_switch_1",
        "out_switch_2",
        "out_balance_0_0",
        "out_balance_1_0",
        "out_balance_2_0",
        "out_score",
    ]
    for args in ((2.0, -1.5, 0.25, 3.0), (-2.0, 1.5, -0.25, 3.0)):  # the second turns the middle flag on
        want = kernel(Kinematics(*args[:3]), args[3])
        got = sim.run(*args)
        assert list(got[:3]) == list(want.switch), args
        assert [float(v) for v in got[3:6]] == list(want.balance.flatten()), args
        assert float(got[6]) == want.score, args  # the defaulted field


def test_nested_record_through_parameter_and_return() -> None:
    def kernel(n: Nested) -> Nested:
        return Nested(kin=Kinematics(n.kin.pos * n.weight, n.kin.vel, 0.0), weight=n.weight + 1.0)

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["n_kin_pos", "n_kin_vel", "n_kin_accel", "n_weight"]
    assert [p.name for p in sim.outputs] == ["out_kin_pos", "out_kin_vel", "out_kin_accel", "out_weight"]
    want = kernel(Nested(Kinematics(2.0, -1.0, 5.0), 3.0))
    assert [float(v) for v in sim.run(2.0, -1.0, 5.0, 3.0)] == [
        want.kin.pos,
        want.kin.vel,
        want.kin.accel,
        want.weight,
    ]


def test_record_argument_to_an_inlined_helper() -> None:
    def scale(kin: Kinematics, k: float) -> float:
        return kin.pos * k

    def kernel(kin: Kinematics) -> float:
        return scale(kin, 2.0) + kin.vel

    sim = _synth(kernel).numerical_model.elaborate()
    (got,) = sim.run(1.5, -0.5, 0.0)
    assert float(got) == kernel(Kinematics(1.5, -0.5, 0.0))


def test_a_property_of_a_record_is_read_as_the_host_reads_it() -> None:
    def kernel(word: Word, gain: float) -> float:
        return word.si * gain + word.doubled.si

    base = default_options(_FMT)
    options = dataclasses.replace(base, operator=dataclasses.replace(base.operator, ffromint=lean.ffromint()))
    sim = holoso.synthesize(kernel, options, name="kernel").numerical_model.elaborate()
    (got,) = sim.run(37, 0.5)
    assert float(got) == kernel(Word(37), 0.5)


def test_record_construction_conforms_int_into_a_float_field() -> None:
    def kernel(n: int) -> Kinematics:
        return Kinematics(pos=n, vel=n + 1, accel=0.5)

    base = default_options(_FMT)
    options = dataclasses.replace(base, operator=dataclasses.replace(base.operator, ffromint=lean.ffromint()))
    sim = holoso.synthesize(kernel, options, name="kernel").numerical_model.elaborate()
    got = sim.run(3)
    assert all(isinstance(v, holoso.FloatValue) for v in got)
    assert [float(v) for v in got] == [3.0, 4.0, 0.5]


def test_records_join_across_runtime_branches() -> None:
    def kernel(x: float) -> Kinematics:
        if x > 0.0:
            found = Kinematics(x, 1.0, 0.0)
        else:
            found = Kinematics(-x, -1.0, 0.0)
        return found

    sim = _synth(kernel).numerical_model.elaborate()
    for x in (2.5, -2.5):
        want = kernel(x)
        assert [float(v) for v in sim.run(x)] == [want.pos, want.vel, want.accel]


def test_record_returned_across_a_residual_loop() -> None:
    def helper(x: float) -> Kinematics:
        while x < 8.0:
            x = x * 2.0
        return Kinematics(x, 0.0, 0.0)

    def kernel(x: float) -> float:
        return helper(x).pos

    sim = _synth(kernel).numerical_model.elaborate()
    for x in (1.0, 3.0, 9.0):
        (got,) = sim.run(x)
        assert float(got) == kernel(x)


def test_kw_only_fields_bind_by_name_and_flatten_in_field_order() -> None:
    @dataclass(frozen=True, kw_only=True)
    class Pair:
        first: float
        second: float

    def kernel(x: float) -> Pair:
        return Pair(second=x, first=x + 1.0)

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == ["out_first", "out_second"]
    assert [float(v) for v in sim.run(2.0)] == [3.0, 2.0]


def test_captured_record_instances_fold_and_convert() -> None:
    cfg = Kinematics(2.0, 0.5, -1.0)

    def helper(kin: Kinematics) -> float:
        return kin.pos + kin.vel

    def folding(x: float) -> float:  # a captured instance passed to an annotated helper stays fold-friendly
        return helper(cfg) * x

    sim = _synth(folding).numerical_model.elaborate()
    (got,) = sim.run(2.0)
    assert float(got) == folding(2.0)

    def returned(x: float) -> Kinematics:  # a returned captured instance converts and flattens
        return cfg

    sim2 = _synth(returned).numerical_model.elaborate()
    assert [float(v) for v in sim2.run(0.0)] == [2.0, 0.5, -1.0]

    def defaulted(x: float) -> float:  # a captured instance as a construction argument admits structurally
        return Nested(weight=x, kin=cfg).kin.pos

    sim3 = _synth(defaulted).numerical_model.elaborate()
    (got3,) = sim3.run(1.0)
    assert float(got3) == 2.0


def test_tuple_parameters_decompose_through_the_shared_walk() -> None:
    @dataclass(frozen=True)
    class Tagged:
        flags: tuple[bool, bool]
        gain: float

    def kernel(pair: tuple[float, float], t: Tagged) -> float:
        base = pair[0] * t.gain + pair[1]
        return base if t.flags[0] else -base

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["pair_0", "pair_1", "t_flags_0", "t_flags_1", "t_gain"]
    for args in ((1.5, -0.5, True, False, 2.0), (1.5, -0.5, False, True, 2.0)):
        (got,) = sim.run(*args)
        assert float(got) == kernel((args[0], args[1]), Tagged((args[2], args[3]), args[4]))


def test_same_typed_sibling_record_fields_are_not_a_cycle() -> None:
    def kernel(s: Siblings) -> float:
        return s.left.pos + s.right.vel

    sim = _synth(kernel).numerical_model.elaborate()
    assert len(sim.inputs) == 6
    (got,) = sim.run(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert float(got) == 1.0 + 5.0


def test_frozen_instance_attribute_folds_with_no_state_slots() -> None:
    class Filter:
        def __init__(self) -> None:
            self.cfg = Kinematics(4.0, 0.0, 0.0)
            self.acc = 0.0

        def step(self, x: float) -> float:
            self.acc = self.acc + x * self.cfg.pos
            return self.acc

    result = holoso.synthesize(Filter().step, default_options(_FMT), name="kernel")
    sim = result.numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["x"]  # cfg contributed no ports and no slots
    assert float(sim.run(1.5)[0]) == 6.0
    assert float(sim.run(1.0)[0]) == 10.0


def test_an_array_beside_a_record_stays_mutable() -> None:
    def embed(x: float) -> float:
        arr = np.array([x, x])
        rec = Decision(switch=(True, True, True), balance=np.array([[x], [x], [x]]))
        held = rec.balance
        arr[0] = 1.0  # arr is untouched by the record
        held2 = held  # noqa: F841
        return float(rec.balance[0, 0]) + float(arr[0])

    sim = _synth(embed).numerical_model.elaborate()
    for x in (2.5, -0.75):
        assert float(sim.run(x)[0]) == embed(x)


def test_captured_record_instances_join_across_runtime_branches() -> None:
    left = Kinematics(1.0, 2.0, 3.0)
    right = Kinematics(4.0, 5.0, 6.0)

    def kernel(flag: bool) -> Kinematics:
        if flag:
            value = left
        else:
            value = right
        return value

    sim = _synth(kernel).numerical_model.elaborate()
    assert [float(v) for v in sim.run(True)] == [1.0, 2.0, 3.0]
    assert [float(v) for v in sim.run(False)] == [4.0, 5.0, 6.0]

    def mixed(x: float) -> Kinematics:  # a captured instance joining a constructed record of the same class
        if x > 0.0:
            value = left
        else:
            value = Kinematics(x, x + 1.0, 0.0)
        return value

    sim2 = _synth(mixed).numerical_model.elaborate()
    assert [float(v) for v in sim2.run(1.0)] == [1.0, 2.0, 3.0]
    assert [float(v) for v in sim2.run(-2.0)] == [-2.0, -1.0, 0.0]

    third = Kinematics(7.0, 8.0, 9.0)

    def three_arms(x: float) -> Kinematics:  # the join is closed over its own record result
        if x > 1.0:
            value = left
        elif x > 0.0:
            value = right
        else:
            value = third
        return value

    sim3 = _synth(three_arms).numerical_model.elaborate()
    assert [float(v) for v in sim3.run(2.0)] == [1.0, 2.0, 3.0]
    assert [float(v) for v in sim3.run(0.5)] == [4.0, 5.0, 6.0]
    assert [float(v) for v in sim3.run(-1.0)] == [7.0, 8.0, 9.0]


@dataclass(frozen=True)
class Labeled:
    label: str  # inadmissible as a value, so admission at a join must poison lazily, not refuse eagerly
    gain: float


def test_an_unread_captured_record_join_builds() -> None:
    left = Labeled("a", 1.0)
    right = Labeled("b", 2.0)

    def unread(flag: bool, x: float) -> float:
        if flag:
            value = left
        else:
            value = right
        return x

    sim = _synth(unread).numerical_model.elaborate()
    assert float(sim.run(True, 5.0)[0]) == 5.0


def test_per_field_kw_only_records_construct() -> None:
    @dataclass(frozen=True)
    class Mixed:
        first: float = dataclasses.field(kw_only=True)  # the generated signature reorders; binding is by name
        second: float = 0.0

    def kernel(x: float) -> Mixed:
        return Mixed(x, first=x + 1.0)

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.outputs] == ["out_first", "out_second"]
    assert [float(v) for v in sim.run(2.0)] == [3.0, 2.0]


@dataclass(frozen=True)
class _Level:
    raw: float
    scale: float

    def __float__(self) -> float:
        return self.raw * self.scale

    def __bool__(self) -> bool:
        return self.raw != 0.0


class _Trim:
    def __init__(self) -> None:
        self.offset = 0.25

    def __float__(self) -> float:
        return self.offset * 2.0

    def __bool__(self) -> bool:
        return self.offset > 1.0


_TRIM = _Trim()


def test_a_record_and_a_captured_object_answer_every_cast_through_its_own_method() -> None:
    def kernel(level: _Level, x: float) -> tuple[float, bool, float, bool]:
        return float(level) * x, bool(level), float(_TRIM) + x, bool(_TRIM)

    sim = _synth(kernel).numerical_model.elaborate()
    for raw, scale, x in ((3.0, 0.5, 2.0), (0.0, 4.0, -1.5), (-7.0, 0.125, 0.25)):
        scaled, nonzero, trimmed, above = sim.run(raw, scale, x)
        want = kernel(_Level(raw, scale), x)
        assert (float(scaled), nonzero, float(trimmed), above) == want, (raw, scale, x)


@dataclass(frozen=True)
class _Flag:
    on: bool

    def __int__(self):  # type: ignore[no-untyped-def]
        return self.on  # a bool, which Python takes as an int


def test_an_int_cast_method_may_answer_a_bool() -> None:
    def count(flag: _Flag) -> int:
        return int(flag)

    sim = _synth(count).numerical_model.elaborate()
    for on in (False, True):
        (got,) = sim.run(on)
        assert isinstance(got, holoso.IntValue) and int(got) == int(on)  # what the host answers, without its warning


@dataclass(frozen=True)
class _Empty:
    GAIN: ClassVar[float] = 2.5
    bias = 0.5

    @property
    def twice(self) -> float:
        return 2.0 * self.GAIN


@dataclass(frozen=True)
class _HoldsEmpties:
    e: _Empty
    k: float
    u: tuple[()]


def test_empty_tuple_and_field_less_record_parameters_decompose_to_no_ports() -> None:
    def kernel(u: tuple[()], x: float, e: _Empty, h: _HoldsEmpties) -> float:
        acc = x * e.GAIN + e.bias + e.twice + h.k + h.e.bias
        for _ in (*u, *h.u):
            acc = acc + 1.0
        return acc + float(len(u) + len(h.u))

    sim = _synth(kernel).numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["x", "h_k"]
    for x, k in ((2.0, 3.0), (-1.5, 0.25)):
        (got,) = sim.run(x, k)
        assert float(got) == kernel((), x, _Empty(), _HoldsEmpties(_Empty(), k, ()))


def test_a_kernel_whose_parameters_are_all_empty_has_no_input_ports() -> None:
    def kernel(u: tuple[()], e: _Empty) -> float:
        return e.GAIN + float(len(u))

    sim = _synth(kernel).numerical_model.elaborate()
    assert sim.inputs == []
    (got,) = sim.run()
    assert float(got) == kernel((), _Empty())


def test_an_empty_parameter_joins() -> None:
    def joined(u: tuple[()], e: _Empty, c: bool, x: float) -> float:
        chosen = u if c else ()
        record = e if c else _Empty()
        return x * record.bias + float(len(chosen))

    sim = _synth(joined).numerical_model.elaborate()
    assert [p.name for p in sim.inputs] == ["c", "x"]
    for c, x in ((True, 1.0), (False, 2.0)):
        (got,) = sim.run(c, x)
        assert float(got) == joined((), _Empty(), c, x)


@dataclass(frozen=True)
class _MissingFallback:
    x: float
    y: float

    def __getattr__(self, name: str) -> object:
        return 0.0


_CAPTURED_FALLBACK = _MissingFallback(1.5, -0.5)


def test_a_record_class_defining_getattr_reads_its_fields() -> None:
    # CPython calls `__getattr__` only for a missing attribute, and a record's fields always exist, whether the record
    # arrives as a parameter, is built in the kernel or is captured.
    def kernel(r: _MissingFallback, x: float) -> float:
        local = _MissingFallback(r.y, x)
        return r.x * local.y + local.x + _CAPTURED_FALLBACK.x * _CAPTURED_FALLBACK.y

    sim = _synth(kernel).numerical_model.elaborate()
    for args in ((2.0, -1.5, 0.25), (0.5, 3.0, -1.0)):
        (got,) = sim.run(*args)
        assert float(got) == kernel(_MissingFallback(*args[:2]), args[2])


@dataclass(frozen=True)
class _OffsetOnConstruction:
    x: float

    def __init__(self, x: float) -> None:
        object.__setattr__(self, "x", x + 1.0)


@dataclass(frozen=True)
class _OffsetAfterConstruction:
    x: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", self.x + 1.0)


@dataclass(frozen=True)
class _ScaledOnRead:
    x: float

    def __getattribute__(self, name: str) -> Any:
        found = object.__getattribute__(self, name)
        return found * 10.0 if name == "x" else found


@pytest.mark.parametrize("record", [_OffsetOnConstruction, _OffsetAfterConstruction, _ScaledOnRead])
def test_a_record_running_host_code_never_answers_otherwise_than_the_host(record: Callable[[float], Any]) -> None:
    # The compiler mirrors the generated constructor and reads fields as storage; host code in either place diverges.
    def kernel(x: float) -> float:
        return record(x).x  # type: ignore[no-any-return]

    try:
        sim = _synth(kernel).numerical_model.elaborate()
    except UnsupportedConstruct:
        return
    for x in (1.5, -0.25):
        assert float(sim.run(x)[0]) == kernel(x)


class _NonNegative:
    def __set_name__(self, owner: type, name: str) -> None:
        self._name = "_" + name

    def __get__(self, obj: object, objtype: type | None = None) -> float:
        return 0.0 if obj is None else float(getattr(obj, self._name))

    def __set__(self, obj: object, value: float) -> None:
        object.__setattr__(obj, self._name, max(value, 0.0))


@dataclass(frozen=True)
class _Calibration:
    gain: float = _NonNegative()  # type: ignore[assignment]


def test_a_descriptor_field_never_answers_otherwise_than_the_host() -> None:
    # The descriptor clamps the gain as the record is constructed, which a structural construction would skip.
    def kernel(g: float, x: float) -> float:
        return _Calibration(g).gain * x

    try:
        sim = _synth(kernel).numerical_model.elaborate()
    except UnsupportedConstruct:
        return
    for g, x in ((-2.0, 1.0), (3.0, 2.0)):
        assert float(sim.run(g, x)[0]) == kernel(g, x)
