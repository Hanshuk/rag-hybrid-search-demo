from .bm25 import BM25Index
from .chunking import chunk_documents, load_documents
from .dense import DenseIndex
from .fusion import reciprocal_rank_fusion
from .models import Answer, SearchHit
from .rerank import rerank
from .tokenize import sentences, tokenize

ABSTAIN_MESSAGE = (
    "I don't have enough evidence in the indexed documents to answer that. "
    "Try rephrasing, or add a document that covers it."
)


class RagPipeline:
    """Hybrid retrieval + grounded extractive answering.

    Answers are assembled from retrieved sentences verbatim, each followed by
    its citation, so the demo never invents text. An LLM generator could be
    added behind answer() later; it would still receive only these chunks.
    """

    def __init__(self, chunks, embedder=None, abstain_threshold: float = 0.18):
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, embedder=embedder)
        self.abstain_threshold = abstain_threshold

    @classmethod
    def from_directory(cls, directory, **kwargs):
        docs = load_documents(directory)
        return cls(chunk_documents(docs), **kwargs)

    def search(self, query: str, k: int = 5, candidates: int = 20) -> list:
        bm25_hits = self.bm25.search(query, k=candidates)
        dense_hits = self.dense.search(query, k=candidates)
        fused = reciprocal_rank_fusion([bm25_hits, dense_hits])
        by_id = {c.chunk_id: c for c in self.chunks}
        bm25_scores = {c.chunk_id: s for c, s in bm25_hits}
        dense_scores = {c.chunk_id: s for c, s in dense_hits}
        hits = [
            SearchHit(
                chunk=by_id[chunk_id],
                score=rrf,
                bm25_score=bm25_scores.get(chunk_id, 0.0),
                dense_score=dense_scores.get(chunk_id, 0.0),
                rrf_score=rrf,
            )
            for chunk_id, rrf in fused.items()
        ]
        return rerank(query, hits)[:k]

    def answer(self, question: str, k: int = 5, max_sentences: int = 2) -> Answer:
        hits = self.search(question, k=k)
        # Coverage gate: dense hashing collisions can rank an unrelated chunk
        # first, so require real query-term evidence in the top chunk.
        weak = (not hits or hits[0].rerank_score < self.abstain_threshold
                or hits[0].features.get("coverage", 0.0) < 0.34)
        if weak:
            confidence = hits[0].rerank_score if hits else 0.0
            return Answer(question, ABSTAIN_MESSAGE, True, [], hits, round(confidence, 4))

        query_terms = set(tokenize(question))
        min_overlap = 2 if len(query_terms) >= 3 else 1
        picked, citations = [], []
        # Prefer sentences from the top document; other documents only fill
        # remaining slots, which keeps answers focused.
        ordered = ([h for h in hits if h.chunk.doc_id == hits[0].chunk.doc_id]
                   + [h for h in hits if h.chunk.doc_id != hits[0].chunk.doc_id])
        for hit in ordered:
            ranked = sorted(
                sentences(hit.chunk.text),
                key=lambda s: len(query_terms & set(tokenize(s))),
                reverse=True,
            )
            for sentence in ranked:
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap < min_overlap or sentence in picked:
                    continue
                picked.append(f"{sentence} {hit.chunk.citation}")
                if hit.chunk.citation not in citations:
                    citations.append(hit.chunk.citation)
                break  # at most one sentence per chunk keeps sources diverse
            if len(picked) >= max_sentences:
                break

        if not picked:
            # Fall back to the single best-overlapping sentence, if any.
            best = max(
                ((len(query_terms & set(tokenize(s))), s, hit)
                 for hit in hits for s in sentences(hit.chunk.text)),
                default=(0, None, None), key=lambda item: item[0])
            if best[0] == 0:
                return Answer(question, ABSTAIN_MESSAGE, True, [], hits,
                              round(hits[0].rerank_score, 4))
            picked = [f"{best[1]} {best[2].chunk.citation}"]
            citations = [best[2].chunk.citation]
        return Answer(question, " ".join(picked), False, citations, hits,
                      round(hits[0].rerank_score, 4))
