import math
from collections import Counter, defaultdict

from .tokenize import tokenize


class BM25Index:
    """Classic Okapi BM25 over chunks (k1=1.5, b=0.75)."""

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokenize(c.title + " " + c.text)) for c in self.chunks]
        self.doc_lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = (sum(self.doc_lengths) / len(self.doc_lengths)) if self.chunks else 0
        doc_freq = defaultdict(int)
        for tf in self.term_freqs:
            for term in tf:
                doc_freq[term] += 1
        n = len(self.chunks)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def search(self, query: str, k: int = 10) -> list:
        terms = tokenize(query)
        scored = []
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            length_norm = 1 - self.b + self.b * (self.doc_lengths[i] / (self.avg_length or 1))
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1)) / (
                    freq + self.k1 * length_norm
                )
            if score > 0:
                scored.append((self.chunks[i], score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]
