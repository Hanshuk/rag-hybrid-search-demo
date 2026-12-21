# RAG Hybrid Search Demo

A personal demo (December 2026) of a retrieval-augmented generation pipeline
with **hybrid search**: BM25 keyword retrieval and dense vector retrieval run
side by side, their rankings are merged with reciprocal-rank fusion, an
explainable feature reranker reorders the candidates, and answers are
assembled from retrieved sentences with citations — or the system abstains
when the evidence is weak.

This is a learning/portfolio project, not a production system. It runs
offline with zero dependencies and no API keys.

## Honest status

- The default "dense" embedder is a **deterministic hashing embedder**
  (signed feature hashing over unigrams + bigrams). It captures lexical
  overlap, not learned semantics. It exists so the pipeline is runnable and
  testable anywhere; a real embedding model plugs in behind the same
  `EmbeddingProvider` interface (`ExternalEmbeddingAdapter` is an untested
  stub showing where).
- Answers are **extractive**: sentences copied verbatim from retrieved
  chunks, each with a `[doc#chunk]` citation. No LLM is called, so nothing
  is hallucinated — and nothing is paraphrased either. A generator could be
  added behind `RagPipeline.answer()` and would receive only cited chunks.
- The vector index is in-memory cosine search. `VectorStoreAdapter` marks
  where pgvector or Qdrant would replace it.
- Sample documents and the evaluation QA set are synthetic, written for
  this demo. Eval numbers below describe this toy corpus only.

## Architecture

```
data/sample_docs/*.md
        │  ingestion: load + title extraction        chunking.py
        ▼
sentence-aware chunks (≤70 words, 1-sentence overlap, stable hashed IDs)
        │
        ├──────────────► BM25 index (Okapi, k1=1.5, b=0.75)   bm25.py
        └──────────────► Dense index (hashing embeddings)      dense.py
                                │
                     reciprocal-rank fusion (k=60)             fusion.py
                                │
                     feature reranker                          rerank.py
                     (rrf, term coverage, exact phrase,
                      title match, dense score — all inspectable)
                                │
                     grounded answer or abstention             pipeline.py
                     (verbatim sentences + citations;
                      abstains if top-chunk query coverage < 0.34)
```

Why hybrid? BM25 is exact on rare terms (invoice numbers, error codes,
names); dense retrieval is forgiving of wording differences. RRF merges the
two rankings without needing their incompatible score scales to agree.

## Run it

```bash
PYTHONPATH=src python3 -m rag_hybrid.cli ingest
PYTHONPATH=src python3 -m rag_hybrid.cli search "duplicate webhook idempotency"
PYTHONPATH=src python3 -m rag_hybrid.cli ask "What happens when a membership payment fails?"
PYTHONPATH=src python3 -m rag_hybrid.cli ask "How do I bake sourdough bread?"   # abstains
PYTHONPATH=src python3 -m rag_hybrid.cli eval
PYTHONPATH=src python3 -m rag_hybrid.cli serve --port 8000   # POST /ask, POST /search, GET /health
```

Point `--docs` at your own folder of `.md`/`.txt` files to search them.

Docker:

```bash
docker build -t rag-hybrid .
docker run -p 8000:8000 rag-hybrid
curl -X POST localhost:8000/ask -d '{"question": "What is the API rate limit?"}'
```

## Evaluation

`data/eval_qa.json` holds 10 synthetic questions with known relevant
documents. `eval` reports precision@5 and MRR (chunk-level), recall@5
(document-level), an abstention rate, and a faithfulness proxy (share of
answer content tokens present in the cited chunks — near 1.0 by
construction for extractive answers; it becomes meaningful if a generative
model is added). On the bundled corpus: recall@5 1.0, MRR 1.0,
precision@5 0.38 (only 1–2 chunks per document are relevant, so precision
is capped low at k=5 — a property of the toy corpus, reported as-is).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

10 tests cover chunking stability, embedder determinism, RRF agreement,
hybrid ranking, cited answers, abstention, eval metrics, and the HTTP API.
CI runs the tests plus an eval smoke test on every push.

## What production would add

Real embedding model + pgvector/Qdrant; PDF/HTML ingestion; a cross-encoder
reranker; an LLM generator constrained to cited chunks with citation
checking; per-tenant access control on documents (retrieval must respect
permissions, not just relevance); query logging and a larger, human-labelled
eval set; incremental indexing instead of rebuild-on-start.
