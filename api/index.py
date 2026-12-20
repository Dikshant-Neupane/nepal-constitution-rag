"""Vercel WSGI entry point.

The index (embedding model + reranker) loads lazily on the first /ask so
the home page and /health answer immediately. On a cold instance the first
question also downloads the models, so it can take close to a minute;
later questions on the same instance are fast.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")
_index = None


def _get_index():
    global _index
    if _index is None:
        from app.rag import load_index

        _index = load_index(os.path.join(ROOT, "data"))
    return _index


def _send(start_response, body, status="200 OK", content_type="application/json"):
    payload = body if isinstance(body, bytes) else body.encode("utf-8")
    start_response(status, [("Content-Type", content_type),
                            ("Content-Length", str(len(payload)))])
    return [payload]


def app(environ, start_response):
    path = environ.get("PATH_INFO") or "/"
    method = environ.get("REQUEST_METHOD", "GET")

    if path in ("/", "/index.html"):
        with open(os.path.join(ROOT, "app", "static", "index.html"), "rb") as fh:
            return _send(start_response, fh.read(),
                         content_type="text/html; charset=utf-8")

    if path == "/health":
        return _send(start_response, json.dumps(
            {"status": "ok", "index_loaded": _index is not None,
             "chunks": len(_index.chunks) if _index else None}))

    if path == "/ask" and method == "POST":
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
            payload = json.loads(environ["wsgi.input"].read(length) or b"{}")
            question = str(payload["question"]).strip()
            top_k = int(payload.get("top_k", 5))
        except (ValueError, KeyError, TypeError):
            return _send(start_response, json.dumps({"error": "bad request"}),
                         "400 Bad Request")
        if not 3 <= len(question) <= 500 or not 1 <= top_k <= 20:
            return _send(start_response, json.dumps({"error": "bad request"}),
                         "400 Bad Request")
        from app.rag import answer

        return _send(start_response,
                     json.dumps(answer(_get_index(), question, top_k)))

    return _send(start_response, json.dumps({"error": "not found"}),
                 "404 Not Found")
