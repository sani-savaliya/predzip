"""Exhaustive round-trip exactness tests — the #1 requirement.

decompress(compress(x)) == x must hold for ALL inputs. These tests cover
the categories called out in the spec plus randomized fuzzing.
"""

from __future__ import annotations

import os
import random

import pytest

from predzip.codec import compress, decompress

# --- Named representative cases -------------------------------------------

CASES = {
    "empty": b"",
    "single_zero": b"\x00",
    "single_ff": b"\xff",
    "single_mid": b"\x7f",
    "two_bytes": b"\x00\xff",
    "repetitive_short": b"aaaaaaaaaa",
    "repetitive_long": b"ab" * 5000,
    "all_same_byte": b"\x42" * 1000,
    "natural_text": (
        b"the quick brown fox jumps over the lazy dog. " * 50
    ),
    "every_byte_value": bytes(range(256)),
    "every_byte_value_x4": bytes(range(256)) * 4,
    "newlines_and_tabs": b"line1\n\tline2\r\n\tline3\n" * 100,
    "json_like": b'{"key": "value", "n": 123, "list": [1,2,3]}' * 80,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_roundtrip_named(name: str) -> None:
    data = CASES[name]
    assert decompress(compress(data)) == data


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_roundtrip_across_orders(order: int) -> None:
    for data in CASES.values():
        assert decompress(compress(data, order=order)) == data


# --- Randomized / fuzz cases ----------------------------------------------


@pytest.mark.parametrize("seed", range(25))
def test_roundtrip_random_bytes(seed: int) -> None:
    rng = random.Random(seed)
    length = rng.randint(0, 2000)
    data = bytes(rng.randrange(256) for _ in range(length))
    assert decompress(compress(data)) == data


@pytest.mark.parametrize("seed", range(15))
def test_roundtrip_biased_random(seed: int) -> None:
    """Skewed distributions (mostly a few byte values) — the model's sweet spot."""
    rng = random.Random(1000 + seed)
    alphabet = [rng.randrange(256) for _ in range(rng.randint(1, 6))]
    length = rng.randint(0, 3000)
    data = bytes(rng.choice(alphabet) for _ in range(length))
    assert decompress(compress(data)) == data


def test_roundtrip_os_urandom_large() -> None:
    data = os.urandom(10_000)
    assert decompress(compress(data)) == data


def test_roundtrip_all_byte_lengths_small() -> None:
    """Every length 0..300 of incrementing bytes must round-trip exactly."""
    for n in range(301):
        data = bytes((i * 7) % 256 for i in range(n))
        assert decompress(compress(data)) == data


def test_roundtrip_idempotent_double_compress() -> None:
    data = b"compress me twice " * 100
    once = compress(data)
    twice = compress(once)
    assert decompress(decompress(twice)) == data
