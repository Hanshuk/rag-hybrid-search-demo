from .embeddings import HashingEmbedder, cosine


class DenseIndex:
    """In-memory cosine index. Replace with pgvector/Qdrant at scale."""

    def __init__(self, chunks, embedder=None):
        self.chunks = list(chunks)
        self.embedder = embedder or HashingEmbedder()
        self.vectors = [self.embedder.embed(c.title + " " + c.text) for c in self.chunks]

    def search(self, query: str, k: int = 10) -> list:
        query_vector = self.embedder.embed(query)
        scored = [
            (chunk, cosine(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]
