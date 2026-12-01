import io

from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app, get_detector

TEXT = ("Short. This sentence is a lot longer than the one before it, in fact. Tiny. "
        "Another medium length sentence goes here today. Ok.")


class FakeDetector:
    def predict_ai_probability(self, image):
        return 0.9


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_text_validation():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/v1/analyze/text", json={"text": ""}).status_code == 422


def test_image_endpoint_returns_503_without_model():
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        client.app.state.detector = None
        r = client.post("/v1/analyze/image", files={"file": ("a.png", _png_bytes(), "image/png")})
        assert r.status_code == 503


def test_image_endpoint_with_fake_detector():
    app.dependency_overrides[get_detector] = lambda: FakeDetector()
    try:
        with TestClient(app) as client:
            png = ("a.png", _png_bytes(), "image/png")
            r = client.post("/v1/analyze/image", files={"file": png})
            body = r.json()
            assert r.status_code == 200
            assert body["label"] == "likely_ai" and body["ai_probability"] == 0.9
            txt = ("a.txt", b"hello", "text/plain")
            assert client.post("/v1/analyze/image", files={"file": txt}).status_code == 400
            huge = ("a.bin", b"0" * (11 * 1024 * 1024), "image/png")
            assert client.post("/v1/analyze/image", files={"file": huge}).status_code == 413
    finally:
        app.dependency_overrides.clear()


def test_text_only_report_is_uncertain_and_uses_template():
    with TestClient(app) as client:
        body = client.post("/v1/analyze/text", json={"text": TEXT}).json()
        assert body["verdict"] == "uncertain" and body["explained_by"] == "template"
        assert body["text_signals"]["sentence_count"] == 5


def test_combined_endpoint_image_only_and_validation():
    with TestClient(app) as client:
        client.app.state.detector = FakeDetector()
        png = ("a.png", _png_bytes(), "image/png")
        body = client.post("/v1/analyze", files={"file": png}).json()
        assert body["verdict"] == "likely_ai" and body["signals_used"] == ["image"]
        assert body["text_signals"] is None
        assert client.post("/v1/analyze").status_code == 400


def test_combined_endpoint_image_and_text_uses_both_signals():
    with TestClient(app) as client:
        client.app.state.detector = FakeDetector()
        png = ("a.png", _png_bytes(), "image/png")
        body = client.post("/v1/analyze", files={"file": png}, data={"text": TEXT}).json()
        assert body["signals_used"] == ["image", "text"]
        assert body["text_signals"]["sentence_count"] == 5
