from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str = ""
    position: int = 0

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}#{self.position}]"


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    features: dict = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    citations: list
    hits: list
    confidence: float
