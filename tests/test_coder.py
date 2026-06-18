"""Edge-case tests for the arithmetic coder and predictor primitives."""

from __future__ import annotations

import pytest

from predzip.arithmetic import (
    MAX_TOTAL,
    ArithmeticDecoder,
    ArithmeticEncoder,
    cumulative,
    find_symbol,
)
from predzip.predictor import (
    ALPHABET_SIZE,
    ContextModelPredictor,
    NeuralPredictor,
    Predictor,
)


def _roundtrip_symbols(symbols: list[int], freqs: list[int]) -> list[int]:
    """Encode then decode a fixed symbol list against a fixed model."""
    enc = ArithmeticEncoder()
    for s in symbols:
        lo, hi, total = cumulative(freqs, s)
        enc.encode(lo, hi, total)
    blob = enc.finish()

    dec = ArithmeticDecoder(blob)
    out = []
    total = sum(freqs)
    for _ in symbols:
        target = dec.decode_target(total)
        sym, lo, hi, _ = find_symbol(freqs, target)
        dec.decode_update(lo, hi, total)
        out.append(sym)
    return out


def test_coder_uniform_model() -> None:
    freqs = [1] * ALPHABET_SIZE
    symbols = [0, 255, 128, 7, 200, 0, 0, 255]
    assert _roundtrip_symbols(symbols, freqs) == symbols


def test_coder_skewed_model() -> None:
    freqs = [1] * ALPHABET_SIZE
    freqs[65] = 5000  # heavily favor 'A'
    symbols = [65, 65, 65, 66, 65, 0, 255, 65]
    assert _roundtrip_symbols(symbols, freqs) == symbols


def test_coder_single_symbol() -> None:
    freqs = [1] * ALPHABET_SIZE
    assert _roundtrip_symbols([42], freqs) == [42]


def test_coder_long_run_same_symbol() -> None:
    freqs = [1] * ALPHABET_SIZE
    freqs[10] = 100
    symbols = [10] * 500
    assert _roundtrip_symbols(symbols, freqs) == symbols


def test_cumulative_basic() -> None:
    freqs = [2, 3, 5]
    assert cumulative(freqs, 0) == (0, 2, 10)
    assert cumulative(freqs, 1) == (2, 5, 10)
    assert cumulative(freqs, 2) == (5, 10, 10)


def test_find_symbol_basic() -> None:
    freqs = [2, 3, 5]
    assert find_symbol(freqs, 0)[0] == 0
    assert find_symbol(freqs, 1)[0] == 0
    assert find_symbol(freqs, 2)[0] == 1
    assert find_symbol(freqs, 4)[0] == 1
    assert find_symbol(freqs, 5)[0] == 2
    assert find_symbol(freqs, 9)[0] == 2


def test_find_symbol_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        find_symbol([2, 3, 5], 10)


def test_encode_rejects_bad_interval() -> None:
    enc = ArithmeticEncoder()
    with pytest.raises(ValueError):
        enc.encode(5, 2, 10)  # low >= high


def test_encode_rejects_oversized_total() -> None:
    enc = ArithmeticEncoder()
    with pytest.raises(ValueError):
        enc.encode(0, 1, MAX_TOTAL + 1)


def test_decode_target_rejects_oversized_total() -> None:
    dec = ArithmeticDecoder(b"\x00\x00\x00\x00")
    with pytest.raises(ValueError):
        dec.decode_target(MAX_TOTAL + 1)


# --- Predictor -------------------------------------------------------------


def test_predictor_satisfies_protocol() -> None:
    p = ContextModelPredictor(order=2)
    assert isinstance(p, Predictor)


def test_predictor_freqs_all_positive() -> None:
    p = ContextModelPredictor(order=3)
    for byte in b"hello world hello world":
        freqs = p.freqs()
        assert len(freqs) == ALPHABET_SIZE
        assert all(f >= 1 for f in freqs)
        p.update(byte)


def test_predictor_learns_repetition() -> None:
    """After seeing 'A' many times, P(A) should dominate."""
    p = ContextModelPredictor(order=2)
    for _ in range(50):
        p.update(65)
    freqs = p.freqs()
    assert freqs[65] == max(freqs)


def test_predictor_deterministic() -> None:
    a = ContextModelPredictor(order=3)
    b = ContextModelPredictor(order=3)
    for byte in b"determinism is required for lossless decoding":
        assert a.freqs() == b.freqs()
        a.update(byte)
        b.update(byte)


def test_predictor_rejects_bad_order() -> None:
    with pytest.raises(ValueError):
        ContextModelPredictor(order=-1)


def test_predictor_rejects_bad_symbol() -> None:
    p = ContextModelPredictor(order=1)
    with pytest.raises(ValueError):
        p.update(256)


def test_neural_predictor_is_stub() -> None:
    with pytest.raises(NotImplementedError):
        NeuralPredictor()
