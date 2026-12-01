from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import hardening


def test_rate_limit_returns_429():
    hardening._hits.clear()
    app = FastAPI()
    hardening.install(app)

    @app.post("/x")
    def x():
        return {}

    c = TestClient(app)
    codes = [c.post("/x").status_code for _ in range(hardening.RATE_LIMIT + 1)]
    assert codes[-1] == 429 and codes[0] == 200
