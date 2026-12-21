"""Explainable feature reranker.

A production system would use a cross-encoder here. This demo uses transparent
features so every ranking decision can be inspected and unit-tested.
"""
from .tokenize import tokenize

WEIGHTS = {
    "rrf": 0.35,
    "coverage": 0.30,
    "phrase": 0.15,
    "title": 0.10,
    "dense": 0.10,
}


def rerank(query: str, hits: list) -> list:
    query_terms = set(tokenize(query))
    phrase = " ".join(tokenize(query, keep_stopwords=True))
    max_rrf = max((h.rrf_score for h in hits), default=0.0) or 1.0
    for hit in hits:
        chunk_terms = set(tokenize(hit.chunk.text))
        title_terms = set(tokenize(hit.chunk.title))
        coverage = len(query_terms & chunk_terms) / len(query_terms) if query_terms else 0.0
        features = {
            "rrf": hit.rrf_score / max_rrf,
            "coverage": coverage,
            "phrase": 1.0 if phrase and phrase in hit.chunk.text.lower() else 0.0,
            "title": len(query_terms & title_terms) / len(query_terms) if query_terms else 0.0,
            "dense": max(0.0, min(1.0, hit.dense_score)),
        }
        hit.features = {k: round(v, 4) for k, v in features.items()}
        hit.rerank_score = sum(WEIGHTS[k] * v for k, v in features.items())
        hit.score = hit.rerank_score
    hits.sort(key=lambda h: h.rerank_score, reverse=True)
    return hits
