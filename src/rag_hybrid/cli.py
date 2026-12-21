import argparse
import json
from pathlib import Path

from .api import serve
from .chunking import load_documents
from .evaluate import evaluate
from .pipeline import RagPipeline

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = ROOT / "data" / "sample_docs"
DEFAULT_QA = ROOT / "data" / "eval_qa.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rag-hybrid",
                                     description="Hybrid BM25 + dense RAG demo")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS),
                        help="directory of .md/.txt documents")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="show what ingestion/chunking produces")
    search = sub.add_parser("search", help="hybrid search with score breakdown")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    ask = sub.add_parser("ask", help="grounded extractive answer with citations")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    ev = sub.add_parser("eval", help="run the synthetic QA evaluation")
    ev.add_argument("--qa", default=str(DEFAULT_QA))
    ev.add_argument("-k", type=int, default=5)
    server = sub.add_parser("serve", help="start the stdlib HTTP API")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "ingest":
        docs = load_documents(args.docs)
        pipeline = RagPipeline.from_directory(args.docs)
        print(f"{len(docs)} documents -> {len(pipeline.chunks)} chunks")
        for chunk in pipeline.chunks:
            print(f"  {chunk.citation} {chunk.title}: {chunk.text[:80]}...")
        return 0

    pipeline = RagPipeline.from_directory(args.docs)
    if args.command == "search":
        for hit in pipeline.search(args.query, k=args.k):
            print(f"{hit.score:.3f} {hit.chunk.citation} {hit.chunk.title}")
            print(f"      bm25={hit.bm25_score:.2f} dense={hit.dense_score:.3f} "
                  f"rrf={hit.rrf_score:.4f} features={hit.features}")
            print(f"      {hit.chunk.text[:160]}")
    elif args.command == "ask":
        result = pipeline.answer(args.question, k=args.k)
        print(result.answer)
        print(f"\n[abstained={result.abstained} confidence={result.confidence} "
              f"citations={result.citations}]")
    elif args.command == "eval":
        print(json.dumps(evaluate(pipeline, args.qa, k=args.k), indent=2))
    elif args.command == "serve":
        serve(pipeline, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
