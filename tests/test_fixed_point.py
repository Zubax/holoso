"""Fixed-point and integer-enumeration boundaries the shipped example does not reach, checked against CPython."""

import dataclasses
import enum
import sys
from pathlib import Path

import holoso

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from fixed_point_pi import Current, Fault  # noqa: E402


class Mode(enum.IntEnum):
    IDLE = 0
    RUN = 3


@dataclasses.dataclass(frozen=True)
class Sample:
    current: Current
    mode: Mode


class Monitor:
    def __init__(self) -> None:
        self.offset = Current(-5)

    def __call__(self, sample: Sample, mask: Fault, /) -> tuple[int, Fault]:
        level = int(sample.current) - int(self.offset) if sample.mode == Mode.RUN else 0
        return level, mask | Fault.OVERCURRENT


def test_enumerations_and_records_cross_the_boundary_as_integers() -> None:
    result = holoso.synthesize(
        Monitor().__call__, holoso.Options(operator=holoso.OperatorOptions(), wmultiplier=18), name="monitor"
    )
    assert [p.name for p in result.input_ports] == ["in_sample_current_word", "in_sample_mode", "in_mask"]
    sim = result.numerical_model.elaborate()
    for word, mode, mask in ((100, Mode.RUN, Fault(0)), (-2048, Mode.RUN, Fault.SATURATED), (7, Mode.IDLE, Fault(0))):
        got = sim.run(word, int(mode), int(mask))
        assert all(isinstance(v, holoso.IntValue) for v in got)
        assert [int(v) for v in got] == list(Monitor()(Sample(Current(word), mode), mask))


@dataclasses.dataclass(frozen=True)
class _Reading:
    word: int

    def __int__(self) -> int:
        return self.word


@dataclasses.dataclass(frozen=True)
class _Offset(_Reading):
    offset: int

    def __int__(self) -> int:
        return self.word + self.offset


def _doubled(reading: _Reading) -> int:
    return 2 * int(reading)


def test_a_base_class_annotation_admits_a_subclass_record() -> None:
    def kernel(word: int) -> int:
        return _doubled(_Offset(word, 3))

    result = holoso.synthesize(
        kernel, holoso.Options(operator=holoso.OperatorOptions(), wmultiplier=18), name="doubled"
    )
    sim = result.numerical_model.elaborate()
    for word in (0, 5, -2048):
        got = sim.run(word)[0]
        assert isinstance(got, holoso.IntValue) and int(got) == kernel(word)
