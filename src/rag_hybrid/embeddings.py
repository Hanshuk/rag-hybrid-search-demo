"""Embedding providers.

The default provider is a deterministic hashing embedder so the demo runs
offline with no API key and no model download. It captures lexical overlap
(unigrams + bigrams), NOT learned semantics. Swap in a real provider behind
the same interface for production use.
"""
import hashlib
import math
from typing import Protocol

from .tokenize import tokenize


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list:
        ...


class HashingEmbedder:
    """Signed feature hashing into a fixed-size, L2-normalised vector."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def embed(self, text: str) -> list:
        tokens = tokenize(text)
        features = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.sha256(feature.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            # Bigrams are rarer and more specific, so weight them higher.
            vector[index] += sign * (1.6 if " " in feature else 1.0)
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class ExternalEmbeddingAdapter:
    """Stub for a hosted/self-hosted embedding model. Intentionally untested.

    Implement embed() with your provider's client, batching, retries and
    caching, then pass an instance to RagPipeline(embedder=...).
    """

    def embed(self, text: str) -> list:
        raise NotImplementedError("wire up a real embedding provider here")


class VectorStoreAdapter:
    """Stub showing where pgvector/Qdrant would replace the in-memory index."""

    def upsert(self, chunk_id: str, vector: list, payload: dict) -> None:
        raise NotImplementedError("wire up pgvector or Qdrant here")

    def search(self, vector: list, k: int) -> list:
        raise NotImplementedError("wire up pgvector or Qdrant here")


def cosine(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are normalised
