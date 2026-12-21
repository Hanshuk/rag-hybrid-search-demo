import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_hybrid.api import make_handler
from rag_hybrid.chunking import chunk_document, load_documents
from rag_hybrid.embeddings import HashingEmbedder, cosine
from rag_hybrid.evaluate import evaluate, faithfulness_proxy
from rag_hybrid.fusion import reciprocal_rank_fusion
from rag_hybrid.models import Document
from rag_hybrid.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parents[1]


class ChunkingTests(unittest.TestCase):
    def test_loads_sample_docs_with_titles(self):
        docs = load_documents(ROOT / "data" / "sample_docs")
        self.assertEqual(len(docs), 6)
        self.assertIn("Membership Billing Policy", [d.title for d in docs])

    def test_chunking_overlaps_and_stable_ids(self):
        doc = Document("d", "T", " ".join(
            f"Sentence number {i} has several useful words inside it." for i in range(30)))
        first = chunk_document(doc, max_words=40)
        second = chunk_document(doc, max_words=40)
        self.assertGreater(len(first), 1)
        self.assertEqual([c.chunk_id for c in first], [c.chunk_id for c in second])


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline.from_directory(ROOT / "data" / "sample_docs")

    def test_hashing_embedder_is_deterministic(self):
        embedder = HashingEmbedder()
        self.assertEqual(embedder.embed("payment webhook"), embedder.embed("payment webhook"))
        self.assertGreater(cosine(embedder.embed("payment webhook retry"),
                                  embedder.embed("payment webhook")), 0.3)

    def test_rrf_rewards_agreement(self):
        a, b, c = self.pipeline.chunks[:3]
        fused = reciprocal_rank_fusion([[(a, 9), (b, 1)], [(a, 0.9), (c, 0.1)]])
        self.assertGreater(fused[a.chunk_id], fused[b.chunk_id])

    def test_hybrid_search_finds_webhook_doc(self):
        hits = self.pipeline.search("duplicate webhook idempotency", k=3)
        self.assertEqual(hits[0].chunk.doc_id, "payment-webhooks")
        self.assertGreater(hits[0].bm25_score, 0)
        self.assertIn("coverage", hits[0].features)

    def test_answer_is_grounded_and_cited(self):
        result = self.pipeline.answer("What happens when a membership payment fails?")
        self.assertFalse(result.abstained)
        self.assertIn("[membership-billing#", result.answer)
        self.assertTrue(result.citations)

    def test_abstains_on_unrelated_question(self):
        result = self.pipeline.answer("How do I bake sourdough bread at home?")
        self.assertTrue(result.abstained)
        self.assertEqual(result.citations, [])


class EvalAndApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline.from_directory(ROOT / "data" / "sample_docs")

    def test_evaluation_metrics(self):
        report = evaluate(self.pipeline, ROOT / "data" / "eval_qa.json", k=5)
        self.assertEqual(report["cases"], 10)
        self.assertGreaterEqual(report["recall@5"], 0.9)
        self.assertGreaterEqual(report["mrr"], 0.7)
        self.assertGreater(report["faithfulness_proxy"], 0.8)

    def test_faithfulness_proxy(self):
        self.assertEqual(faithfulness_proxy("grace period [x#0]",
                                            ["the grace period lasts"]), 1.0)
        self.assertLess(faithfulness_proxy("quantum bananas", ["grace period"]), 0.5)

    def test_http_api(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pipeline))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/ask",
                data=json.dumps({"question": "What is the API rate limit?"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read())
            self.assertFalse(payload["abstained"])
            self.assertIn("six hundred", payload["answer"])
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
