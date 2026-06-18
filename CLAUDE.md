# predzip — project notes for Claude

Predictive lossless compressor: pluggable predictor + arithmetic coder.
Based on "Language Modeling Is Compression" (Delétang et al., 2023,
arXiv:2309.10668).

## The one rule
**Lossless exact round-trip is non-negotiable.** `decompress(compress(x)) == x`
for ALL inputs (empty, single byte, repetitive, text, random). Any change
to the predictor or coder MUST keep `tests/test_roundtrip.py` green. The
encoder and decoder must see *byte-identical* frequency vectors in the same
order — that is what makes decoding exact.

## Key files
- `src/predzip/arithmetic.py` — 32-bit integer range coder (encoder +
  decoder, bit-plus-follow underflow). The fragile, load-bearing part.
- `src/predzip/predictor.py` — `Predictor` protocol, baseline
  `ContextModelPredictor` (adaptive order-k, deterministic), and the
  `NeuralPredictor` stub (future upgrade — do NOT implement here).
- `src/predzip/codec.py` — container format + the encode/decode drive loop;
  `_normalize` keeps frequency totals under the coder's `MAX_TOTAL`.
- `src/predzip/cli.py` — typer CLI: `compress`, `decompress`, `ratio`.

## Invariants
- Predictor `freqs()` returns 256 entries, every one `>= 1`.
- Predictor is deterministic and updates only on already-coded bytes.
- `_normalize` is applied identically on encode and decode.
- Frequency total must stay `<= MAX_TOTAL` (range-coder constraint).

## Build & test
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Style
Light deps only (typer; pytest/pytest-cov for dev). No torch/transformers/
network. Small typed files, explicit errors, immutable-friendly. Honesty in
claims: only comparative statements actually measured.
