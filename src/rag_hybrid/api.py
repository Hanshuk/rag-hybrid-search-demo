"""Stdlib HTTP API (no dependencies): GET /health, POST /search, POST /ask."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(pipeline):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send({"status": "ok", "chunks": len(pipeline.chunks)})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._send({"error": "invalid JSON"}, 400)
            query = str(payload.get("query") or payload.get("question") or "").strip()
            if not query:
                return self._send({"error": "query is required"}, 400)
            k = max(1, min(20, int(payload.get("k", 5))))
            if self.path == "/search":
                hits = pipeline.search(query, k=k)
                self._send({"query": query, "hits": [
                    {"citation": h.chunk.citation, "title": h.chunk.title,
                     "text": h.chunk.text, "score": round(h.score, 4),
                     "bm25": round(h.bm25_score, 4),
                     "dense": round(h.dense_score, 4),
                     "features": h.features} for h in hits]})
            elif self.path == "/ask":
                result = pipeline.answer(query, k=k)
                self._send({"question": query, "answer": result.answer,
                            "abstained": result.abstained,
                            "citations": result.citations,
                            "confidence": result.confidence})
            else:
                self._send({"error": "not found"}, 404)

    return Handler


def serve(pipeline, host: str = "127.0.0.1", port: int = 8000):
    server = ThreadingHTTPServer((host, port), make_handler(pipeline))
    print(f"Serving on http://{host}:{port}  (POST /ask, POST /search)")
    server.serve_forever()
