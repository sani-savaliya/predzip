"""Tests for the container format, ratio behavior, and the CLI."""

from __future__ import annotations

import gzip
import random
from pathlib import Path

import pytest
from typer.testing import CliRunner

from predzip.arithmetic import MAX_TOTAL
from predzip.codec import (
    MAGIC,
    CorruptArchiveError,
    _normalize,
    compress,
    decompress,
)
from predzip.cli import app

runner = CliRunner()

REPETITIVE = b"the quick brown fox. " * 500


def _dna(n: int, seed: int = 7) -> bytes:
    """Small-alphabet (4-symbol) data — the context model's sweet spot."""
    rng = random.Random(seed)
    return bytes(rng.choice(b"ACGT") for _ in range(n))


def _varied_english(words: int, seed: int = 7) -> bytes:
    """High-variety natural-language-like text with few long verbatim repeats."""
    rng = random.Random(seed)
    vocab = "the of and to in a is that it for as with on was by an be at".split()
    return " ".join(rng.choice(vocab) for _ in range(words)).encode()


def test_header_has_magic() -> None:
    blob = compress(b"hello")
    assert blob.startswith(MAGIC)


def test_empty_compresses_to_header_only() -> None:
    blob = compress(b"")
    assert decompress(blob) == b""
    assert blob.startswith(MAGIC)


def test_compress_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        compress("not bytes")  # type: ignore[arg-type]


def test_decompress_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        decompress("not bytes")  # type: ignore[arg-type]


def test_decompress_rejects_short_blob() -> None:
    with pytest.raises(CorruptArchiveError):
        decompress(b"PZ")


def test_decompress_rejects_bad_magic() -> None:
    bogus = b"XXXX" + b"\x00" * 9
    with pytest.raises(CorruptArchiveError):
        decompress(bogus)


def test_normalize_passes_through_when_small() -> None:
    freqs = [1] * 256
    assert _normalize(freqs) is freqs


def test_normalize_scales_down_huge_totals() -> None:
    freqs = [MAX_TOTAL] * 256  # total vastly exceeds MAX_TOTAL
    scaled = _normalize(freqs)
    assert sum(scaled) <= MAX_TOTAL
    assert all(f >= 1 for f in scaled)  # decodability preserved


def test_roundtrip_survives_normalization_pressure() -> None:
    """A long, highly skewed stream pushes blended totals toward MAX_TOTAL."""
    data = b"A" * 200_000 + b"B" * 5
    assert decompress(compress(data)) == data


def test_lossless_on_repetitive() -> None:
    """Lossless on a verbatim-repeated phrase (gzip's LZ77 home turf).

    We do NOT claim predzip beats gzip here: a long exact repeat is exactly
    what LZ-based gzip is best at, while the order-k model still pays
    per-byte entropy. We only assert the round-trip is exact.
    """
    data = REPETITIVE
    blob = compress(data)
    assert decompress(blob) == data


@pytest.mark.parametrize(
    "data",
    [
        _dna(20_000),
        _varied_english(8_000),
    ],
    ids=["dna_small_alphabet", "varied_english"],
)
def test_lossless_and_beats_gzip_where_model_wins(data: bytes) -> None:
    """On the model's sweet spot, predzip is lossless AND smaller than gzip.

    These are measured, honest comparative cases: small-alphabet data (DNA)
    and high-variety natural-language text, where local statistics help more
    than LZ dictionary matching.
    """
    blob = compress(data)
    assert decompress(blob) == data  # lossless gate
    gz = gzip.compress(data, compresslevel=9)
    assert len(blob) < len(gz), (
        f"predzip {len(blob)} should beat gzip {len(gz)} on this input"
    )


def test_lossless_on_random_even_if_larger() -> None:
    import os

    data = os.urandom(4000)
    blob = compress(data)
    assert decompress(blob) == data  # lossless is non-negotiable on random too


# --- CLI -------------------------------------------------------------------


def test_cli_compress_decompress_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "input.txt"
    src.write_bytes(REPETITIVE)
    pz = tmp_path / "input.pz"
    restored = tmp_path / "restored.txt"

    r1 = runner.invoke(app, ["compress", str(src), "-o", str(pz)])
    assert r1.exit_code == 0, r1.output
    assert pz.exists()

    r2 = runner.invoke(app, ["decompress", str(pz), "-o", str(restored)])
    assert r2.exit_code == 0, r2.output
    assert restored.read_bytes() == REPETITIVE


def test_cli_compress_default_output(tmp_path: Path) -> None:
    src = tmp_path / "data.bin"
    src.write_bytes(b"abc" * 100)
    r = runner.invoke(app, ["compress", str(src)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "data.bin.pz").exists()


def test_cli_ratio(tmp_path: Path) -> None:
    src = tmp_path / "sample.txt"
    src.write_bytes(REPETITIVE)
    r = runner.invoke(app, ["ratio", str(src)])
    assert r.exit_code == 0, r.output
    assert "original:" in r.output
    assert "predzip:" in r.output
    assert "gzip" in r.output
    assert "lossless round-trip: OK" in r.output


def test_cli_missing_file(tmp_path: Path) -> None:
    r = runner.invoke(app, ["compress", str(tmp_path / "nope.txt")])
    assert r.exit_code == 1
    assert "not found" in r.output


def test_cli_ratio_empty_file(tmp_path: Path) -> None:
    src = tmp_path / "empty.txt"
    src.write_bytes(b"")
    r = runner.invoke(app, ["ratio", str(src)])
    assert r.exit_code == 0, r.output
    assert "lossless round-trip: OK" in r.output
