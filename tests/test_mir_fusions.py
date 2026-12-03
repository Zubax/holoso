"""
Directional-infinity composite recognition (`isinf(x) and x > 0` -> one classifier), asserted on public
artifacts: the classifier landings the emitted microcode ROM's comments list, pooled `fcmp` presence/absence, and model
values against CPython.
"""

import math
from collections.abc import Callable

import holoso
from holoso import FloatFormat, OperatorOptions, Options

from ._modelref import instantiated_modules
from ._public import landings
from . import _options as lean

_OPTIONS = Options(operator=OperatorOptions(fcmp=lean.fcmp()), ffmt=FloatFormat(6, 18), wmultiplier=18)


def _directional(a: float, b: float, c: float, d: float) -> tuple[bool, ...]:
    return (
        math.isinf(a) and a > 0.0,
        b < 0.0 and math.isinf(b),
        math.isinf(-c) and -c > 0.0,
        0.0 > d and math.isinf(d),
    )


def _reused(x: float) -> tuple[bool, ...]:
    inf = math.isinf(x)
    pos = x > 0.0
    return inf and pos, inf, pos


def _shared(x: float) -> tuple[bool, ...]:
    inf = math.isinf(x)
    return inf and x > 0.0, inf and x < 0.0


def _classified(kernel: Callable[..., tuple[bool, ...]], name: str) -> tuple[holoso.SynthesisResult, dict[str, int]]:
    result = holoso.synthesize(kernel, _OPTIONS, name=name)
    landed = landings(result.verilog_output.verilog)
    return result, {
        kind: sum(f"={kind}(" in landing for landing in landed) for kind in ("isposinf", "isneginf", "isfinite")
    }


def _sweep(result: holoso.SynthesisResult, kernel: Callable[..., tuple[bool, ...]], values: tuple[float, ...]) -> None:
    model = result.numerical_model.elaborate()
    arity = len(result.input_ports)
    for x in values:
        args = [x] * arity
        assert model.run(*args) == list(kernel(*args)), f"x={x}"


def test_directional_inf_composites_lower_to_one_classifier() -> None:
    result, classifiers = _classified(_directional, "directional_inf")
    assert classifiers == {"isposinf": 2, "isneginf": 2, "isfinite": 0}
    assert "cmp" not in instantiated_modules(result)
    _sweep(result, _directional, (math.inf, -math.inf, 1.0, -1.0, 0.0))
    # Each of these makes a different lane true, which the common-operand sweep cannot tell apart.
    model = result.numerical_model.elaborate()
    inf = math.inf
    for args in ((inf, 0.0, 0.0, 0.0), (0.0, -inf, 0.0, 0.0), (0.0, 0.0, -inf, 0.0), (0.0, 0.0, 0.0, -inf)):
        assert model.run(*args) == list(_directional(*args)), args


def test_directional_inf_fusion_preserves_reused_predicates() -> None:
    result, classifiers = _classified(_reused, "directional_inf_reused")
    assert classifiers == {"isposinf": 0, "isneginf": 0, "isfinite": 1}
    assert "cmp" in instantiated_modules(result)
    _sweep(result, _reused, (math.inf, -math.inf, 1.0, -1.0))


def test_directional_inf_fusion_suppresses_predicate_shared_only_by_fused_ands() -> None:
    result, classifiers = _classified(_shared, "directional_inf_shared")
    assert classifiers == {"isposinf": 1, "isneginf": 1, "isfinite": 0}
    assert "cmp" not in instantiated_modules(result)
    _sweep(result, _shared, (math.inf, -math.inf, 1.0, -1.0))
