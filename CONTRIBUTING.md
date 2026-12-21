# Contributing

Thanks for looking at this demo. It is a personal learning project
(December 2026), not a production system — contributions that keep that
honest framing are welcome.

## Run it locally (zero dependencies, offline)

Requires Python 3.11+. No installs and no API keys:

```bash
PYTHONPATH=src python3 -m rag_hybrid.cli ingest
PYTHONPATH=src python3 -m rag_hybrid.cli search "duplicate webhook idempotency"
PYTHONPATH=src python3 -m rag_hybrid.cli ask "What happens when a membership payment fails?"
PYTHONPATH=src python3 -m rag_hybrid.cli ask "How do I bake sourdough bread?"   # abstains
PYTHONPATH=src python3 -m rag_hybrid.cli eval
PYTHONPATH=src python3 -m rag_hybrid.cli serve --port 8000
```

Point `--docs` at your own folder of `.md`/`.txt` files to search them,
or use Docker:

```bash
docker build -t rag-hybrid .
docker run -p 8000:8000 rag-hybrid
```

## Run the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite covers chunking stability, embedder determinism, reciprocal-rank
fusion, hybrid ranking, cited answers, abstention, eval metrics, and the
HTTP API. CI also runs an eval smoke test on every push.

## Making changes

- The default dense embedder is a deterministic hashing embedder (lexical
  overlap, not learned semantics). Real embedding models plug in behind
  the `EmbeddingProvider` interface; keep the offline default working.
- Answers are extractive with `[doc#chunk]` citations and the pipeline
  abstains on weak evidence. Preserve both behaviours in changes.
- If you change retrieval or reranking, run `eval` before and after and
  report the numbers; the sample corpus and QA set are synthetic, so
  treat metrics as regression checks, not quality claims.
