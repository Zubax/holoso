"""
Cosim of the sign-conditioned reads the bundled examples miss: a folded sign on a state writeback and on output taps,
and the float inline expressions over conditioned or inverted operands -- a directional classifier over a negated
value, a select over a negated magnitude, a cast of an inverted flag -- in a register as wide as the float and in a
wider one. The `remainder`/`pid` specs already cover the inline-firing and phi-arm-install sites.
"""

import dataclasses
import math

import pytest

import holoso
from holoso import FloatFormat
from ._cosim import run_cosim
from ._modelref import default_options
from .hdl.hdl_common import SIMULATORS


class SignHold:
    """Negated-input hold: writes `-a` to persistent state and outputs the negated previous state."""

    def __init__(self) -> None:
        self.acc = 0.0

    def __call__(self, a: float) -> float:
        prev = self.acc
        self.acc = -a
        return -prev


@pytest.mark.cosim
@pytest.mark.parametrize("wint_min", (None, 33))
@pytest.mark.parametrize("sim", SIMULATORS)
def test_sign_conditioning_cosim(sim: str, wint_min: int | None) -> None:
    options = default_options(FloatFormat(wexp=6, wman=18))
    if wint_min is not None:
        options = dataclasses.replace(options, wint_min=wint_min)
    # The module name carries the floor because the two parametrizations build distinct machines: this kernel
    # carries a float, so the wider floor raises the word above it and the wide register outsizes what it holds.
    result = holoso.synthesize(SignHold().__call__, options, name=f"sign_hold_r{options.wint_min}")
    run_cosim(sim, result)


def _conditioned(x: float, y: float, c: bool) -> tuple[bool, float, float]:
    return math.isinf(-x) and -x > 0.0, x if c else -abs(y), float(not c)


@pytest.mark.cosim
@pytest.mark.parametrize("wint_min", (None, 33))
@pytest.mark.parametrize("sim", SIMULATORS)
def test_conditioned_inline_operands_cosim(sim: str, wint_min: int | None) -> None:
    options = default_options(FloatFormat(wexp=6, wman=18))
    if wint_min is not None:
        options = dataclasses.replace(options, wint_min=wint_min)
    result = holoso.synthesize(_conditioned, options, name=f"conditioned_r{options.wint_min}")
    # The infinities decide the classifier, and the default stimulus draws none.
    vectors = [
        {"x": x, "y": y, "c": c}
        for x in (math.inf, -math.inf, 1.5, -2.0, 0.0)
        for y in (2.5, -0.75)
        for c in (True, False)
    ]
    run_cosim(sim, result, vectors)
