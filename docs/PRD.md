# predzip — Product Requirements (PRD)

## Summary
A small, dependency-light, production-quality open-source Python dev-tool
that losslessly compresses and decompresses byte streams using a
**predictor + arithmetic coder** pipeline, demonstrating the framework from
**"Language Modeling Is Compression"** (Delétang et al., DeepMind, 2023,
arXiv:2309.10668).

## Background / paper
The paper observes that next-symbol prediction and lossless compression are
two views of the same problem: feed a predictor's probability distribution
to an arithmetic coder and you get a compressor whose output size tracks the
predictor's cross-entropy. Stronger predictors (large LMs) compress better,
but the construction is predictor-agnostic. predzip implements the
construction with a **classical baseline predictor** and reserves the
neural slot for later.

## Goals
1. **Exact lossless round-trip** for all inputs — the gate requirement.
2. A clean `Predictor` protocol so backends are swappable.
3. A correct, self-contained arithmetic (range) coder.
4. A baseline adaptive order-k context-model predictor (deterministic).
5. A CLI: `compress`, `decompress`, `ratio` (vs. stdlib gzip).
6. Honest measurement — only claims we verified.

## Non-goals (this release)
- The neural predictor (kept as a `NotImplementedError` stub).
- Maximum throughput / C-level speed.
- Beating gzip on random / high-entropy data (information-theoretically
  impossible) or matching the paper's neural-model results.

## Functional requirements
- `compress(data: bytes, order=3) -> bytes`
- `decompress(blob: bytes) -> bytes` with `decompress(compress(x)) == x`.
- Container header stores magic, model order, and original length so the
  decoder emits exactly the right bytes.
- CLI `ratio` prints original / predzip / gzip sizes and ratios, verifies
  losslessness, and flags when gzip wins.

## Quality requirements
- pytest suite with parametrized round-trip exactness over empty, single,
  repetitive, natural-text, full-alphabet, and random inputs, plus seeded
  fuzzing and an all-small-lengths sweep.
- Target 80%+ coverage.
- Typed, small files (<400 lines), explicit error handling.

## Success metrics
- 100% round-trip exactness across the test matrix.
- predzip output smaller than gzip on repetitive/structured text.
- Honest, reproducible `ratio` output.

## Future work
- Implement `NeuralPredictor`: a small byte-level LM producing a 256-way
  next-byte distribution feeding the *same* arithmetic coder (the paper's
  core result). Requires heavy ML dependencies — deliberately out of scope.
- Performance: vectorized cumulative-frequency lookups, optional numpy path.
