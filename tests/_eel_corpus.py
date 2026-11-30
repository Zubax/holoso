"""
The integer corpus: the small stateful kernels of the integer acceptance matrix, plus the residual-loop exit
kernels. The UART rows drive `examples/uart.py` itself over framings the example catalogue does not carry
(8N1 and 8O1 beside its 8E1). This module is the single owner of the integer acceptance matrix
(`INT_CASES` with its vectors and `int_corpus_options`); the public model-vs-CPython acceptance, the retained
UART HIR-oracle rows, the MIR-interpreter qualification, and the cosim subset all feed off it.
"""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import holoso

from ._eeloracle import InputRow

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from uart import OVERSAMPLE, UartRx, UartTx  # noqa: E402
from . import _options as lean


class Crc8:
    """CRC-8/ATM (polynomial 0x07), one byte per transaction, MSB first."""

    def __init__(self) -> None:
        self.crc = 0

    def step(self, byte: int) -> int:
        acc = self.crc ^ byte
        for _ in range(8):
            if (acc & 0x80) == 0x80:
                acc = ((acc << 1) ^ 0x07) & 0xFF
            else:
                acc = (acc << 1) & 0xFF
        self.crc = acc
        return acc


class Lfsr16:
    """Galois LFSR with taps 0xB400 (maximal 16-bit); `advance` gates the shift."""

    def __init__(self) -> None:
        self.state = 0xACE1

    def step(self, advance: bool) -> int:
        if advance:
            if (self.state & 1) == 1:
                self.state = (self.state >> 1) ^ 0xB400
            else:
                self.state = self.state >> 1
        return self.state & 1


class NcoPhase:
    """A 32-bit phase accumulator; the MSB is the square-wave output."""

    def __init__(self) -> None:
        self.phase = 0

    def step(self, increment: int) -> bool:
        self.phase = (self.phase + increment) & 0xFFFFFFFF
        return ((self.phase >> 31) & 1) == 1


class Pwm:
    """A modulo-TOP counter compared against the duty input."""

    def __init__(self, top: int) -> None:
        self._top = top
        self.counter = 0

    def step(self, duty: int) -> bool:
        out = self.counter < duty
        self.counter = self.counter + 1
        if self.counter >= self._top:
            self.counter = 0
        return out


class Debouncer:
    """A counting debouncer: N consecutive disagreeing samples flip the reported level."""

    def __init__(self, n: int) -> None:
        self._n = n
        self.level = False
        self.count = 0

    def step(self, raw: bool) -> bool:
        if raw == self.level:
            self.count = 0
        else:
            self.count = self.count + 1
            if self.count >= self._n:
                self.level = raw
                self.count = 0
        return self.level


class PriorityEncoder:
    """Finds the lowest set bit with a guarded break -- the corpus's loop-exit shape."""

    def __init__(self) -> None:
        self.last = 0

    def step(self, bits: int) -> int:
        position = -1
        for i in range(8):
            if (bits >> i) & 1 == 1:
                position = i
                break
        self.last = position
        return position


def _into_band(x: float) -> float:
    while x > 1.0:
        if x < 2.0:
            return x
        x = x * 0.5
    return x


def band_scan(x: float, floor: float) -> float:
    """A helper returning from inside its own data-dependent scan; its sites converge at the frame exit."""
    return _into_band(x) + floor


def convergence_steps(x: float, tol: float) -> float:
    """Early-exit iteration: halve toward the tolerance, skim the coarse steps, stop after six tallies."""
    err = x
    steps = 0.0
    while err > tol:
        err = err * 0.5
        if err > 16.0:
            continue
        steps = steps + 1.0
        if steps > 6.0:
            break
    return err + steps * 0.001


def rows(name: str, values: Sequence[float | bool | int]) -> list[InputRow]:
    return [{name: value} for value in values]


def uart_tx_vectors() -> list[InputRow]:
    idle = 16 * 11 + 4
    result: list[InputRow] = [{"start": True, "char": 0xA5}]
    result += [{"start": False, "char": 0}] * idle
    result += [{"start": True, "char": 0x0F}, {"start": True, "char": 0xFF}]
    result += [{"start": False, "char": 0}] * idle
    return result


def uart_rx_vectors(parity: bool | None) -> list[InputRow]:
    """
    Frames shaped for the receiver's own mode: a parity bit only where the mode carries one, and a parity fault and a
    framing fault on separate frames, so that each error flag is driven on its own.
    """

    def frame(char: int, *, flip_parity: bool = False, stop: bool = True) -> list[bool]:
        bits = [False] + [(char >> i) & 1 == 1 for i in range(8)]
        if parity is not None:
            bits.append(bool(char.bit_count() % 2) ^ parity ^ flip_parity)
        bits.append(stop)
        return [level for bit in bits for level in [bit] * OVERSAMPLE]

    gap = [True] * 20
    line = [True] * 8 + frame(0x5A) + gap + frame(0x01) + gap
    line += frame(0xC3, flip_parity=True) + gap + frame(0x81, stop=False) + gap
    line += [False] * 4 + gap  # a false start: the line recovers before the first mid-bit sample
    return [{"rx": level} for level in line]


INT_CASES: list[tuple[str, Callable[[], Callable[..., object]], list[InputRow]]] = [
    ("int_uart_tx_8n1", lambda: UartTx(parity=None).tick, uart_tx_vectors()),
    ("int_uart_rx_8o1", lambda: UartRx(parity=True).tick, uart_rx_vectors(True)),
    ("int_uart_rx_8n1", lambda: UartRx(parity=None).tick, uart_rx_vectors(None)),
    ("crc8", lambda: Crc8().step, rows("byte", [0x31, 0x32, 0x33, 0xFF, 0x00, 0x80, 0x01])),
    ("lfsr16", lambda: Lfsr16().step, rows("advance", [True] * 20 + [False] * 2 + [True] * 3)),
    ("nco_phase", lambda: NcoPhase().step, rows("increment", [0x40000000] * 5 + [0x3FFFFFFF] * 3 + [1, 0])),
    ("pwm", lambda: Pwm(top=5).step, rows("duty", [3] * 12 + [0] * 3 + [5] * 6)),
    ("priority_encoder", lambda: PriorityEncoder().step, rows("bits", [0b1000, 0b0101, 0b0000, 0xFF, 0x80, 1])),
    (
        "debouncer",
        lambda: Debouncer(n=3).step,
        rows("raw", [False, True, False, True, True, True, True, False, False, False, True, False, False, False]),
    ),
]


def int_corpus_options() -> holoso.Options:
    """
    `NcoPhase` masks with `0xFFFFFFFF` and adds a `2**30` increment to a value already that wide, so the word
    must hold `2**33` for the sum to stay exact -- anything narrower saturates and a comparison against CPython's
    arithmetic becomes a comparison against the rails.
    """
    return holoso.Options(
        operator=holoso.OperatorOptions(
            fadd=lean.fadd(),
            fmul=lean.fmul(),
            fdivsqrt=lean.fdivsqrt(),
            fmul_ilog2=lean.fmul_ilog2(),
            fcmp=lean.fcmp(),
            ffromint=lean.ffromint(),
            frint=lean.frint(),
        ),
        ffmt=holoso.FloatFormat(wexp=8, wman=23),
        wint_min=34,
        wmultiplier=18,
    )
