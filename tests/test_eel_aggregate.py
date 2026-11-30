"""
Aggregate semantics, driven black-box through the differential oracle, or through the public numerical model where
the host cannot run the kernel.
"""

import math
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int64

import holoso
from holoso import OperatorOptions, Options
from holoso._eel import lower

from ._eeloracle import assert_hir_matches_reference
from ._modelref import DEFAULT_UNROLL_MAX_TRIPS
from . import _options as lean

_MIN_OPTIONS = Options(operator=OperatorOptions(fadd=lean.fadd()), wmultiplier=18)

type _Row = Mapping[str, float | bool | int]

_TABLE = (2.0, 4.0, 8.0)
_GRID = [[1.0, 2.0], [3.0, 4.0]]
_ARRAY = np.array([[1.0, 2.0], [3.0, 4.0]])
_WITH_NAN = (1.0, float("nan"))


def _oracle(fn: Callable[..., object], vectors: Sequence[_Row]) -> None:
    compared = assert_hir_matches_reference(lower(fn, DEFAULT_UNROLL_MAX_TRIPS).hir, fn, vectors, label=fn.__name__)
    assert compared == len(vectors)


# ---------------------------------------------------------------------- constant subscripts follow CPython


def _subscripts(x: float) -> tuple[float, float, float, float]:
    nested = ((1.0, 2.0), (3.0, x))
    return _TABLE[-1], _GRID[1][0], _ARRAY[0][1], nested[1][1]


def _slices(x: float) -> tuple[float, float, float, int]:
    head = _TABLE[:2]
    clamped = _TABLE[1:99]
    rows = _ARRAY[0:1]
    return head[0], clamped[-1], rows[0][1] * x, len(_TABLE[2:2])


def _multi_axis(x: float) -> tuple[float, float, float, float]:
    column = _ARRAY[:, 1]
    row = _ARRAY[1, :]
    block = _ARRAY[0:2, 1:2]
    return _ARRAY[1, 1] * x, column[0], row[0], block[1][0]


def test_constant_subscripts() -> None:
    for fn in (_subscripts, _slices, _multi_axis):
        _oracle(fn, [{"x": 2.0}, {"x": -0.5}])


# ---------------------------------------------------------------------- unpacking and splats


def _unpacks(x: float) -> tuple[float, float, float, float]:
    a, b, c = _TABLE
    r0, r1 = _ARRAY
    p, q = r0[0], r1[1]
    return a + b, c * x, p, q


def test_unpacking() -> None:
    _oracle(_unpacks, [{"x": 1.5}])


def _splats(x: float) -> tuple[float, float, float, float, float, float]:
    seed = (x, 2.0)
    spliced = (0.5, *seed, *_TABLE[:1])
    y = math.hypot(*seed)
    return spliced[0], spliced[1], spliced[2], spliced[3], y, min(*seed)


def test_splats_in_displays_and_calls() -> None:
    _oracle(_splats, [{"x": 3.0}, {"x": -4.0}])


# ---------------------------------------------------------------------- factories and conversions


def _eye_factory(x: float) -> tuple[float, float, float, float, float]:
    identity = np.eye(2)
    identity[0, 1] = x
    another = np.eye(2)
    return (
        float(identity[0, 0]),
        float(identity[0, 1]),
        float(identity[1, 0]),
        float(identity[1, 1]),
        float(another[0, 1]),
    )


def test_np_eye_folds_to_a_fresh_identity() -> None:
    _oracle(_eye_factory, [{"x": 2.0}, {"x": -0.5}])


# ---------------------------------------------------------------------- shape queries and tensor methods


def _shape_queries(x: float) -> tuple[int, int, int, int, int, float]:
    rows, cols = _ARRAY.shape
    flat = _ARRAY.flatten()
    vector = np.array([x, 2.0])
    return rows + cols, _ARRAY.ndim, len(_ARRAY), x.ndim, len(x.shape), vector.T[0] + flat[3]  # type: ignore[attr-defined]


def test_shape_queries_and_scalar_rank_zero() -> None:
    # A plain Python float has no .ndim on the host, so the oracle cannot drive it; pin by public evaluation.
    result = holoso.synthesize(_shape_queries, _MIN_OPTIONS, name="kernel")
    assert [p.name for p in result.output_ports] == ["out_0", "out_1", "out_2", "out_3", "out_4", "out_5"]
    assert [float(v) for v in result.numerical_model.elaborate().run(1.5)] == [4.0, 2.0, 2.0, 0.0, 0.0, 1.5 + 4.0]


# ---------------------------------------------------------------------- shaped parameters and returns


def _matrix_param(m: Float64[np.ndarray, "2 2"]) -> tuple[float, float, float, float]:
    return m[0][0], m[0][1], m[1][0], m[1][1]


def test_matrix_parameter_decomposes_row_major() -> None:
    result = holoso.synthesize(_matrix_param, _MIN_OPTIONS, name="kernel")
    assert [p.name for p in result.input_ports] == ["in_m_0_0", "in_m_0_1", "in_m_1_0", "in_m_1_1"]
    assert [float(v) for v in result.numerical_model.elaborate().run(1.0, 2.0, 3.0, 4.0)] == [1.0, 2.0, 3.0, 4.0]
    _oracle(_matrix_param, [{"m_0_0": 1.0, "m_0_1": 2.0, "m_1_0": 3.0, "m_1_1": 4.0}])


def _tuple_of_tensor(x: float) -> tuple[Float64[np.ndarray, "2"], float]:
    return np.array([x, 2.0]), x + 1.0


def test_aggregate_returns_flatten_row_major() -> None:
    result = holoso.synthesize(_tuple_of_tensor, _MIN_OPTIONS, name="kernel")
    assert [p.name for p in result.output_ports] == ["out_0_0", "out_0_1", "out_1"]
    assert [float(v) for v in result.numerical_model.elaborate().run(3.0)] == [3.0, 2.0, 4.0]


def _dead_nan_element(x: float) -> float:
    return _WITH_NAN[0] * x


def test_a_dead_nan_element_does_not_reject() -> None:
    _oracle(_dead_nan_element, [{"x": 2.0}])


# ---------------------------------------------------------------------- instance attribute reads


class _Base:
    gain = 2.0
    deep = False

    @property
    def doubled(self) -> float:
        return self.gain * 2.0

    @staticmethod
    def offset() -> float:
        return 0.5

    @classmethod
    def is_deep(cls) -> bool:
        return cls.deep

    def method(self) -> float:
        return 1.0


class _Derived(_Base):
    deep = True


_DERIVED = _Derived()
_NAMESPACE = types.SimpleNamespace(value=3.0, table=(1.0, 2.0))


def _instance_reads(x: float) -> float:
    return _NAMESPACE.value * x + _DERIVED.gain + _DERIVED.doubled + _DERIVED.offset() + _NAMESPACE.table[1]  # type: ignore[no-any-return]


def test_instance_reads_resolve_through_the_mro_without_live_calls() -> None:
    _oracle(_instance_reads, [{"x": 2.0}])


def _calls_instance_method(x: float) -> float:
    return _DERIVED.method() * x


def _calls_classmethod(x: float) -> float:
    # The classmethod reads `cls.deep`, overridden in `_Derived`, so a wrong receiver folds the other arm.
    if _DERIVED.is_deep():
        return x + 8.0
    return x - 5.0


def test_instance_and_class_methods_inline_like_helpers() -> None:
    _oracle(_calls_instance_method, [{"x": 2.5}])
    _oracle(_calls_classmethod, [{"x": 1.0}])


class _Slotted:
    __slots__ = ("gain", "count", "table", "unset")

    def __init__(self) -> None:
        self.gain = 2.5
        self.count = 3
        self.table = (0.5, np.array([1.0, 2.0]))


class _SlottedChild(_Slotted):
    __slots__ = ("extra",)

    def __init__(self) -> None:
        super().__init__()
        self.extra = 4.0

    @property
    def doubled(self) -> float:
        return 2.0 * self.gain + self.extra

    def scaled(self, x: float) -> float:
        return self.gain * x + self.extra


_SLOTTED = _Slotted()
_SLOTTED_CHILD = _SlottedChild()
_COMPLEX = complex(1.5, -2.0)
_SLICE = slice(1, 3)


def _reads_slots(x: float) -> float:
    y = _SLOTTED.gain * x + float(_SLOTTED.count) + _SLOTTED.table[0] + _SLOTTED.table[1][1]
    return y + _SLOTTED_CHILD.extra + _SLOTTED_CHILD.doubled + _SLOTTED_CHILD.scaled(x)  # type: ignore[no-any-return]


def _reads_builtin_members(x: float) -> float:
    v = np.array([x, 2.0, 3.0, 4.0])
    return _COMPLEX.real * x + _COMPLEX.imag + v[_SLICE.start] + v[_SLICE.stop]  # type: ignore[no-any-return]


def _reads_an_unset_slot_in_a_dead_arm(x: float) -> float:
    if _SLOTTED.count > 5:
        return x * _SLOTTED.unset  # type: ignore[attr-defined, no-any-return]
    return x * _SLOTTED.gain


def test_a_slot_reads_like_an_instance_dict_entry() -> None:
    for fn in (_reads_slots, _reads_builtin_members, _reads_an_unset_slot_in_a_dead_arm):
        _oracle(fn, [{"x": 2.0}, {"x": -1.5}])


# ---------------------------------------------------------------------- kinds are provenance


def _ragged_chained(a: float, b: float) -> float:
    # Chained m[i][j] on a list, even a ragged one, is plain list indexing.
    m = [[a, b], [a]]
    return m[0][1]


def test_chained_indexing_on_a_ragged_list_stays_valid() -> None:
    _oracle(_ragged_chained, [{"a": 1.5, "b": -2.0}])


# ---------------------------------------------------------------------- captured numpy values


_INT8_TABLE = np.array([120, 7], dtype=np.int8)
_NP_NAN = np.float64("nan")


def _int_dtype_array(x: float) -> float:
    return float(_INT8_TABLE[0]) * x


def test_an_integer_array_capture_folds_width_less() -> None:
    _oracle(_int_dtype_array, [{"x": 2.0}])


def _np_nan_element_dead(x: float) -> float:
    return np.array([_NP_NAN, 2.0])[1] * x  # type: ignore[no-any-return]


def test_a_numpy_nan_element_is_judged_at_its_use() -> None:
    _oracle(_np_nan_element_dead, [{"x": 1.5}])


# ---------------------------------------------------------------------- dtype widths are not modeled


_NP_INT = np.int8(120)
_F32 = np.array([0.5, 0.25], dtype=np.float32)
_F32_SCALAR = np.float32(1.5)
_HUGE = 18446744073709551616


def _np_int_scalar(x: int) -> int:
    return int(_NP_INT + x)


def _narrow_float_reads(x: float) -> float:
    return float(_F32[0]) * x + float(_F32_SCALAR)


def _narrow_param(v: Float32[np.ndarray, "2"]) -> float:
    return float(v[0] + v[1])


def _int_param(v: Int64[np.ndarray, "2"]) -> int:
    return v[0] + v[1]  # type: ignore[no-any-return]


def _int_filled_factory(x: float) -> float:
    return np.full(2, 1)[0] + x  # type: ignore[no-any-return]


def _huge_int_construction(x: float) -> float:
    a = np.array([_HUGE, x])
    return float(a[0])


def _converted(source: Any, dtype: Any = None) -> Any:
    return np.asarray(source, dtype=dtype)


def _dtype_spellings(x: int) -> float:
    narrow = _converted([x, 2 * x], np.float32)
    signed = np.array([x, -x], dtype=np.int32)
    kept = _converted(np.array([x, 3], dtype=np.uint8))  # the source's family, where np.dtype(None) is float64
    return float(narrow[1] + _converted(signed, np.int64)[1] + (kept[1] >> 1))


def test_dtype_widths_fold_into_the_width_less_model() -> None:
    _oracle(_np_int_scalar, [{"x": 3}])
    # Past the int8 range numpy wraps to -126; the width-less model keeps the sum.
    model = holoso.synthesize(_np_int_scalar, Options(operator=OperatorOptions(), wmultiplier=18), name="k")
    (out,) = model.numerical_model.elaborate().run(10)
    assert isinstance(out, holoso.IntValue) and int(out) == 130
    _oracle(_narrow_float_reads, [{"x": 2.0}])
    _oracle(_narrow_param, [{"v_0": 1.5, "v_1": 2.5}])
    _oracle(_int_param, [{"v_0": 3, "v_1": 4}])
    _oracle(_int_filled_factory, [{"x": 2.5}])
    _oracle(_huge_int_construction, [{"x": 1.0}])
    _oracle(_dtype_spellings, [{"x": 5}])


# ---------------------------------------------------------------------- subscripts naming fewer axes than the array has


def _partial_subscripts(x: float) -> tuple[float, float, float, float, int]:
    row = _ARRAY[1,]
    whole = _ARRAY[()]
    rows = _ARRAY[0:1,]
    vector = _ARRAY[0][()]
    return row[0] * x, whole[1, 1], rows[0][1], vector[1], len(_ARRAY[-1,])


def test_a_subscript_takes_whole_every_axis_it_leaves_out() -> None:
    _oracle(_partial_subscripts, [{"x": 2.0}, {"x": -0.5}])


def _store_through_a_whole_array_view(x: float) -> float:
    m = np.array([[x, 1.0], [2.0, 3.0]])
    m[()][0, 1] = 9.0  # `m[()]` is a view of the whole array, so this writes m[0, 1]
    return float(m[0, 1] + m[0, 0])


def test_an_empty_subscript_before_an_index_selects_the_whole_array() -> None:
    _oracle(_store_through_a_whole_array_view, [{"x": 1.5}, {"x": -0.25}])
