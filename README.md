# predzip

**Predictive lossless compression.** A small, honest implementation of the
core idea from **"Language Modeling Is Compression"** (Delétang et al.,
DeepMind, 2023, [arXiv:2309.10668](https://arxiv.org/abs/2309.10668)):

> A good next-symbol predictor combined with an arithmetic coder is a strong
> lossless compressor. Bigger / better predictors compress better — but the
> framework works with *any* predictor.

`predzip` pairs an **arithmetic (range) coder** with a **pluggable
predictor**. The shipped baseline predictor is a classical *adaptive
order-k byte context model* — no neural net, no network, no heavy
dependencies. The neural backend from the paper is left as a clearly
marked stub (`NeuralPredictor`) for a future upgrade.

The #1 guarantee: **`decompress(compress(x)) == x` for every input** —
empty, single byte, repetitive, natural text, and random bytes.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

## CLI

```bash
predzip compress  input.txt -o input.pz
predzip decompress input.pz -o restored.txt
predzip ratio     input.txt
```

`ratio` reports original size, predzip size, and gzip size, verifies the
round-trip is lossless, and is honest about where gzip wins.

## How it works

1. **Predictor** — given the bytes seen so far, produce a probability
   distribution over the next byte (256 symbols). The baseline blends
   order-0..k frequency counts with a uniform floor so every byte stays
   decodable. It is fully *deterministic*: it only learns from bytes that
   have already been coded, so the decoder reproduces every distribution
   the encoder used.
2. **Arithmetic coder** — a 32-bit integer range coder (Witten–Neal–Cleary,
   with bit-plus-follow underflow handling) narrows an interval according
   to each predicted distribution. Better predictions → narrower intervals
   → fewer output bits.
3. **Container** — a tiny header (`magic | order | original-length`) lets
   the decoder produce exactly the right number of bytes and ignore tail
   padding.

```
bytes ──► [Predictor] ──prob──► [Arithmetic Encoder] ──► .pz
.pz   ──► [Arithmetic Decoder] ◄─prob── [Predictor] ──► bytes
```

## Baseline vs. future upgrade

| Component        | Status                                            |
| ---------------- | ------------------------------------------------- |
| Arithmetic coder | Implemented, exact, reversible.                   |
| `ContextModelPredictor` | Implemented baseline (classical statistics).|
| `NeuralPredictor` | **Stub** — raises `NotImplementedError`. This is where the paper's LLM-as-predictor would plug in, unchanged coder. Requires heavy ML deps; out of scope for this release. |

## Honest caveats

- **Speed:** this is a pure-Python, per-byte, big-integer coder. It is
  *slow* compared to gzip (which is C). It optimizes for clarity and
  exactness, not throughput.
- **Random / high-entropy data:** predzip cannot beat the entropy limit.
  On `os.urandom` data it produces ~original size + header and gzip may
  win. The CLI says so.
- **Where predzip wins (measured):** small-alphabet data and
  high-variety natural-language text — places where local byte statistics
  predict well. Examples from the test suite:

  | Input                         | original | predzip | gzip -9 | winner  |
  | ----------------------------- | -------: | ------: | ------: | ------- |
  | DNA, 4-symbol, 20 kB          |   20,000 |   5,108 |   6,267 | predzip |
  | varied English, ~28 kB        |   27,783 |   6,317 |   6,913 | predzip |
  | one phrase repeated 500×      |   10,500 |     520 |      86 | gzip    |
  | "lorem" paragraphs repeated   |   49,800 |   5,552 |     281 | gzip    |

- **Where gzip wins:** long *verbatim* repeats. gzip's LZ77 dictionary
  matches the exact repeated span and collapses it; the order-k model
  still pays per-byte entropy. This is gzip's home turf, and predzip does
  not (and should not) claim to beat it there.
- The classical baseline does **not** reproduce the paper's headline
  results — those come from large neural predictors. predzip demonstrates
  the *framework* and leaves the neural slot open.

## Development

```bash
pytest            # round-trip exactness is the gate; aim 80%+ coverage
```

## License

Apache-2.0 © 2026 Sunny. See [LICENSE](LICENSE).
