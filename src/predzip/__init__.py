"""predzip — predictive lossless compression.

A small, honest implementation of the idea from
"Language Modeling Is Compression" (Deletang et al., DeepMind, 2023,
arXiv:2309.10668): a good next-symbol predictor combined with an
arithmetic (range) coder yields a strong lossless compressor.

The baseline predictor here is a classical adaptive order-k byte
context model. The neural backend described in the paper is left as a
clearly-marked stub (:class:`predzip.predictor.NeuralPredictor`).
"""

from predzip.codec import compress, decompress
from predzip.predictor import (
    ContextModelPredictor,
    NeuralPredictor,
    Predictor,
)

__version__ = "0.1.0"

__all__ = [
    "compress",
    "decompress",
    "Predictor",
    "ContextModelPredictor",
    "NeuralPredictor",
    "__version__",
]
