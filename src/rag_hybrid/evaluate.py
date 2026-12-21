"""Offline evaluation on a small synthetic QA set.

Metrics: precision@k and MRR are chunk-level; recall@k is document-level
(distinct relevant documents retrieved / relevant documents). Faithfulness
is a proxy: share of answer content tokens that appear in the cited chunks.
Extractive answers score near 1.0 by construction; the proxy matters once a
generative model is added.
"""
import json
import re
from pathlib import Path

from .tokenize import tokenize


def faithfulness_proxy(answer_text: str, cited_texts: list) -> float:
    answer_terms = set(tokenize(re.sub(r"\[[^\]]+\]", "", answer_text)))
    if not answer_terms:
        return 0.0
    source_terms = set()
    for text in cited_texts:
        source_terms.update(tokenize(text))
    return len(answer_terms & source_terms) / len(answer_terms)


def evaluate(pipeline, qa_path, k: int = 5) -> dict:
    cases = json.loads(Path(qa_path).read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        relevant = set(case["relevant_doc_ids"])
        hits = pipeline.search(case["question"], k=k)
        retrieved_docs = [h.chunk.doc_id for h in hits]
        relevant_hits = [d for d in retrieved_docs if d in relevant]
        first_rank = next(
            (i for i, d in enumerate(retrieved_docs, 1) if d in relevant), None
        )
        result = pipeline.answer(case["question"], k=k)
        cited = [h.chunk.text for h in result.hits
                 if h.chunk.citation in result.citations]
        rows.append({
            "question": case["question"],
            f"precision@{k}": len(relevant_hits) / k,
            f"recall@{k}": len(set(relevant_hits)) / len(relevant) if relevant else 0.0,
            "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0,
            "abstained": result.abstained,
            "faithfulness_proxy": 0.0 if result.abstained
            else faithfulness_proxy(result.answer, cited),
        })

    def mean(key):
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0

    return {
        "cases": len(rows),
        f"precision@{k}": mean(f"precision@{k}"),
        f"recall@{k}": mean(f"recall@{k}"),
        "mrr": mean("reciprocal_rank"),
        "faithfulness_proxy": mean("faithfulness_proxy"),
        "abstention_rate": round(
            sum(1 for r in rows if r["abstained"]) / len(rows), 4) if rows else 0.0,
        "rows": rows,
    }
