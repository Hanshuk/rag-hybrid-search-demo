def reciprocal_rank_fusion(rankings, k: int = 60) -> dict:
    """RRF: score = sum over rankings of 1 / (k + rank). Rank-based, so the
    very different BM25 and cosine scales never need normalising."""
    fused = {}
    for ranking in rankings:
        for rank, (chunk, _score) in enumerate(ranking, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
    return fused
