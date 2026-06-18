"""Compression codec: glue between predictor and arithmetic coder.

The container format is tiny and self-describing enough to decode exactly:

    magic   : 4 bytes  b"PZ01"
    order   : 1 byte   context-model order used by the predictor
    length  : 8 bytes  original payload length, big-endian unsigned
    payload : the arithmetic-coded bitstream

The original length is the key to exact decoding: the decoder produces
exactly ``length`` symbols and ignores any padding bits at the tail.
"""

from __future__ import annotations

import struct

from predzip.arithmetic import (
    MAX_TOTAL,
    ArithmeticDecoder,
    ArithmeticEncoder,
    cumulative,
    find_symbol,
)
from predzip.predictor import ContextModelPredictor

MAGIC = b"PZ01"
HEADER = struct.Struct(">4sBQ")  # magic, order, length
DEFAULT_ORDER = 3


class CorruptArchiveError(ValueError):
    """Raised when a .pz stream is malformed or truncated."""


def _normalize(freqs: list[int]) -> list[int]:
    """Scale frequencies so their sum stays under the coder's MAX_TOTAL.

    Scaling is deterministic and applied identically on encode and decode
    (both call this on the same input freqs), so it preserves exactness.
    Every entry is kept >= 1 to guarantee decodability.
    """
    total = sum(freqs)
    if total <= MAX_TOTAL:
        return freqs
    scale = total // MAX_TOTAL + 1
    return [max(1, f // scale) for f in freqs]


def compress(data: bytes, order: int = DEFAULT_ORDER) -> bytes:
    """Losslessly compress ``data`` into a .pz byte string."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"data must be bytes, got {type(data).__name__}")
    data = bytes(data)

    header = HEADER.pack(MAGIC, order, len(data))
    if not data:
        return header  # empty payload: header alone round-trips to b""

    predictor = ContextModelPredictor(order=order)
    encoder = ArithmeticEncoder()
    for byte in data:
        freqs = _normalize(predictor.freqs())
        cum_low, cum_high, total = cumulative(freqs, byte)
        encoder.encode(cum_low, cum_high, total)
        predictor.update(byte)
    payload = encoder.finish()
    return header + payload


def decompress(blob: bytes) -> bytes:
    """Decode a .pz byte string back to the exact original bytes."""
    if not isinstance(blob, (bytes, bytearray)):
        raise TypeError(f"blob must be bytes, got {type(blob).__name__}")
    blob = bytes(blob)
    if len(blob) < HEADER.size:
        raise CorruptArchiveError("archive too short to contain a header")

    magic, order, length = HEADER.unpack(blob[: HEADER.size])
    if magic != MAGIC:
        raise CorruptArchiveError(f"bad magic: {magic!r} (expected {MAGIC!r})")
    payload = blob[HEADER.size :]

    if length == 0:
        return b""

    predictor = ContextModelPredictor(order=order)
    decoder = ArithmeticDecoder(payload)
    out = bytearray()
    for _ in range(length):
        freqs = _normalize(predictor.freqs())
        total = sum(freqs)
        target = decoder.decode_target(total)
        symbol, cum_low, cum_high, _ = find_symbol(freqs, target)
        decoder.decode_update(cum_low, cum_high, total)
        out.append(symbol)
        predictor.update(symbol)
    return bytes(out)
