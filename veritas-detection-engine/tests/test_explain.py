from src.agent.explain import OllamaExplainer, template_explanation

FACTS = {"verdict": "likely_ai", "confidence": 0.62, "image_ai_probability": 0.91,
         "burstiness": None, "sentence_count": None, "notes": ["A caveat."]}


def test_template_mentions_verdict_probability_and_notes():
    text = template_explanation(FACTS)
    assert "likely AI-generated" in text and "0.91" in text and "A caveat." in text


def test_explainer_returns_none_when_server_unreachable():
    explainer = OllamaExplainer("http://127.0.0.1:9", "m", timeout=1.0)
    assert explainer.explain(FACTS) is None


def _serve(reply_body: bytes):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply_body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, received


def test_explainer_parses_a_successful_ollama_reply():
    server, received = _serve(b'{"response": "  Looks AI.  "}')
    try:
        explainer = OllamaExplainer(f"http://127.0.0.1:{server.server_port}", "m", timeout=5)
        assert explainer.explain(FACTS) == "Looks AI."
        assert received["path"] == "/api/generate"
        assert b'"stream": false' in received["body"]
    finally:
        server.shutdown()


def test_explainer_rejects_empty_or_malformed_replies():
    for body in (b'{"response": "   "}', b"not json", b'{"other": 1}'):
        server, _ = _serve(body)
        try:
            explainer = OllamaExplainer(f"http://127.0.0.1:{server.server_port}", "m", timeout=5)
            assert explainer.explain(FACTS) is None
        finally:
            server.shutdown()
