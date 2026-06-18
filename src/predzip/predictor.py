"""Next-byte predictors.

A predictor maps the bytes seen so far to a probability distribution over
the next byte (256 possible symbols). The arithmetic coder consumes these
distributions; as long as the encoder and decoder see *identical*
distributions in the same order, the round-trip is exact.

Determinism is therefore the single most important property here: the
model is updated only with bytes that have already been coded, so the
decoder can reproduce every distribution the encoder used.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol, runtime_checkable

# Probabilities are represented as integer frequency counts so that the
# arithmetic coder works in exact integer arithmetic (no float drift).
ALPHABET_SIZE = 256


@runtime_checkable
class Predictor(Protocol):
    """Protocol for an adaptive next-byte predictor.

    Implementations MUST be deterministic: given the same sequence of
    :meth:`update` calls, :meth:`freqs` must return the same counts. This
    is what lets the decoder mirror the encoder exactly.
    """

    def freqs(self) -> list[int]:
        """Return a length-256 list of positive integer frequencies.

        Every entry must be >= 1 so that every byte value remains
        decodable (the coder must never assign zero width to a symbol
        that could legally appear).
        """
        ...

    def update(self, symbol: int) -> None:
        """Advance the model by observing the next byte ``symbol``."""
        ...


class ContextModelPredictor:
    """Adaptive order-k byte context model with low-order fallback.

    The model keeps frequency tables keyed by the last ``order`` bytes,
    plus tables for every shorter context down to order 0. To predict the
    next byte it blends the highest-order context that has been seen with
    the lower-order contexts, then adds a uniform floor so every symbol
    keeps a non-zero probability (required for lossless decoding).

    The blend weights give exponentially more trust to higher-order
    contexts, which captures the paper's intuition (a better predictor
    compresses better) using only classical statistics.
    """

    def __init__(self, order: int = 3) -> None:
        if order < 0:
            raise ValueError(f"order must be >= 0, got {order}")
        self.order = order
        # tables[k] maps a context tuple of length k -> list[256] of counts.
        self._tables: list[dict[tuple[int, ...], list[int]]] = [
            defaultdict(self._new_row) for _ in range(order + 1)
        ]
        self._history: list[int] = []

    @staticmethod
    def _new_row() -> list[int]:
        return [0] * ALPHABET_SIZE

    def _context(self, length: int) -> tuple[int, ...]:
        if length == 0:
            return ()
        return tuple(self._history[-length:])

    def freqs(self) -> list[int]:
        """Blend per-order counts into a positive frequency vector."""
        # Start with a uniform floor so no symbol is ever impossible.
        blended = [1] * ALPHABET_SIZE

        # Weight higher orders much more heavily. The weight for order k is
        # 2**(2k); only contexts actually observed contribute, so unseen
        # high-order contexts gracefully fall back to lower orders.
        usable = min(self.order, len(self._history))
        for k in range(usable + 1):
            ctx = self._context(k)
            row = self._tables[k].get(ctx)
            if row is None:
                continue
            total = sum(row)
            if total == 0:
                continue
            weight = 1 << (2 * k)
            for s in range(ALPHABET_SIZE):
                if row[s]:
                    blended[s] += weight * row[s]
        return blended

    def update(self, symbol: int) -> None:
        if not 0 <= symbol < ALPHABET_SIZE:
            raise ValueError(f"symbol out of range: {symbol}")
        usable = min(self.order, len(self._history))
        for k in range(usable + 1):
            ctx = self._context(k)
            self._tables[k][ctx][symbol] += 1
        self._history.append(symbol)


class NeuralPredictor:
    """Stub for the neural backend from the paper (future upgrade).

    "Language Modeling Is Compression" shows that a large language model
    used as the next-byte predictor compresses dramatically better than
    classical models. Wiring a real model in (e.g. a small transformer
    producing a 256-way softmax over the next byte) is intentionally left
    unimplemented here to keep predzip dependency-light and offline.

    The interface is deliberately identical to :class:`ContextModelPredictor`
    so a neural backend can be dropped in without touching the coder.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "NeuralPredictor is a stub for the future neural backend. "
            "Per 'Language Modeling Is Compression' (Deletang et al., 2023), "
            "this would feed an LLM's next-byte distribution into the same "
            "arithmetic coder. It requires heavy ML dependencies and is not "
            "implemented in this baseline release. Use ContextModelPredictor."
        )

    def freqs(self) -> list[int]:  # pragma: no cover - unreachable stub
        raise NotImplementedError

    def update(self, symbol: int) -> None:  # pragma: no cover - unreachable stub
        raise NotImplementedError
