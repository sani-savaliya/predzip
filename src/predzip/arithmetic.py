"""Integer arithmetic (range) coder.

This is a textbook 32-bit integer arithmetic coder using the
"bit plus follow" technique to handle the E3 underflow condition without
infinite-precision arithmetic. It is driven by an external model that
supplies, at every step, the cumulative frequency interval for a symbol.

The coder is fully reversible: given identical frequency tables at each
step (which the deterministic predictor guarantees), ``decode`` reproduces
exactly the symbols that ``encode`` consumed.

References: Witten, Neal & Cleary, "Arithmetic Coding for Data
Compression" (CACM 1987), adapted to the predictive-model framework of
Deletang et al. (2023).
"""

from __future__ import annotations

from collections.abc import Iterable

# 32-bit precision. TOP_VALUE is the largest representable code value.
PRECISION = 32
TOP_VALUE = (1 << PRECISION) - 1
FIRST_QTR = (TOP_VALUE >> 2) + 1  # 0x40000000
HALF = 2 * FIRST_QTR  # 0x80000000
THIRD_QTR = 3 * FIRST_QTR  # 0xC0000000

# Frequency totals must stay well below FIRST_QTR to avoid range collapse.
# This bounds how large a model's summed frequencies may be.
MAX_TOTAL = FIRST_QTR - 1


class BitWriter:
    """Accumulates bits MSB-first into a bytearray."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._current = 0
        self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self._current = (self._current << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._buffer.append(self._current)
            self._current = 0
            self._nbits = 0

    def getvalue(self) -> bytes:
        """Flush any partial byte (padded with zero bits) and return data."""
        if self._nbits > 0:
            self._buffer.append(self._current << (8 - self._nbits))
            self._current = 0
            self._nbits = 0
        return bytes(self._buffer)


class BitReader:
    """Reads bits MSB-first; yields zero bits past end of stream."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._current = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            if self._pos < len(self._data):
                self._current = self._data[self._pos]
                self._pos += 1
            else:
                # Past the end: feed zero bits. The decoder knows the exact
                # symbol count from the header, so trailing bits are ignored.
                self._current = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._current >> self._nbits) & 1


class ArithmeticEncoder:
    """Encodes symbols given cumulative-frequency intervals."""

    def __init__(self) -> None:
        self._low = 0
        self._high = TOP_VALUE
        self._pending = 0  # count of opposite bits to emit (E3 underflow)
        self._writer = BitWriter()

    def _emit(self, bit: int) -> None:
        self._writer.write_bit(bit)
        while self._pending > 0:
            self._writer.write_bit(bit ^ 1)
            self._pending -= 1

    def encode(self, cum_low: int, cum_high: int, total: int) -> None:
        """Narrow the interval to the slice ``[cum_low, cum_high)/total``."""
        if not 0 <= cum_low < cum_high <= total:
            raise ValueError(
                f"invalid interval: low={cum_low} high={cum_high} total={total}"
            )
        if total > MAX_TOTAL:
            raise ValueError(f"total frequency {total} exceeds MAX_TOTAL")

        width = self._high - self._low + 1
        self._high = self._low + (width * cum_high) // total - 1
        self._low = self._low + (width * cum_low) // total

        while True:
            if self._high < HALF:
                self._emit(0)
            elif self._low >= HALF:
                self._emit(1)
                self._low -= HALF
                self._high -= HALF
            elif self._low >= FIRST_QTR and self._high < THIRD_QTR:
                # E3 underflow: straddling the midpoint. Defer the bit.
                self._pending += 1
                self._low -= FIRST_QTR
                self._high -= FIRST_QTR
            else:
                break
            self._low <<= 1
            self._high = (self._high << 1) | 1

    def finish(self) -> bytes:
        """Flush the final bits that disambiguate the interval."""
        self._pending += 1
        if self._low < FIRST_QTR:
            self._emit(0)
        else:
            self._emit(1)
        return self._writer.getvalue()


class ArithmeticDecoder:
    """Decodes symbols, mirroring :class:`ArithmeticEncoder`."""

    def __init__(self, data: bytes) -> None:
        self._low = 0
        self._high = TOP_VALUE
        self._reader = BitReader(data)
        self._code = 0
        for _ in range(PRECISION):
            self._code = (self._code << 1) | self._reader.read_bit()

    def decode_target(self, total: int) -> int:
        """Return a value in ``[0, total)`` identifying the next symbol's slot."""
        if total > MAX_TOTAL:
            raise ValueError(f"total frequency {total} exceeds MAX_TOTAL")
        width = self._high - self._low + 1
        # Map the current code into the model's [0, total) space.
        target = ((self._code - self._low + 1) * total - 1) // width
        return target

    def decode_update(self, cum_low: int, cum_high: int, total: int) -> None:
        """Commit to the symbol with interval ``[cum_low, cum_high)/total``."""
        width = self._high - self._low + 1
        self._high = self._low + (width * cum_high) // total - 1
        self._low = self._low + (width * cum_low) // total

        while True:
            if self._high < HALF:
                pass
            elif self._low >= HALF:
                self._low -= HALF
                self._high -= HALF
                self._code -= HALF
            elif self._low >= FIRST_QTR and self._high < THIRD_QTR:
                self._low -= FIRST_QTR
                self._high -= FIRST_QTR
                self._code -= FIRST_QTR
            else:
                break
            self._low <<= 1
            self._high = (self._high << 1) | 1
            self._code = (self._code << 1) | self._reader.read_bit()


def cumulative(freqs: Iterable[int], symbol: int) -> tuple[int, int, int]:
    """Return ``(cum_low, cum_high, total)`` for ``symbol`` given ``freqs``.

    ``cum_low`` is the sum of frequencies before ``symbol``; ``cum_high`` is
    that plus the symbol's own frequency; ``total`` is the grand total.
    """
    cum_low = 0
    freq_list = list(freqs)
    for i in range(symbol):
        cum_low += freq_list[i]
    cum_high = cum_low + freq_list[symbol]
    total = cum_low + freq_list[symbol] + sum(freq_list[symbol + 1 :])
    return cum_low, cum_high, total


def find_symbol(freqs: list[int], target: int) -> tuple[int, int, int, int]:
    """Find the symbol whose cumulative interval contains ``target``.

    Returns ``(symbol, cum_low, cum_high, total)``.
    """
    cum = 0
    for symbol, freq in enumerate(freqs):
        if cum + freq > target:
            total = sum(freqs)
            return symbol, cum, cum + freq, total
        cum += freq
    raise ValueError(f"target {target} not within total frequency")
