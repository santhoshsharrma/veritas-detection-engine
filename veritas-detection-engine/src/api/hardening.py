"""CORS (needed for the Chrome extension)
and a per-IP rate limit (each request may trigger an LLM call)."""

import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

RATE_LIMIT = 20  # requests
RATE_WINDOW = 60.0  # seconds
_hits: dict[str, deque] = defaultdict(deque)


def install(app: FastAPI, allowed_origins: list[str] | None = None) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins or ["http://localhost:3000"],
        allow_origin_regex=r"chrome-extension://.*",
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        if request.method == "POST":
            ip = request.client.host if request.client else "unknown"
            now, q = time.monotonic(), _hits[ip]
            while q and now - q[0] > RATE_WINDOW:
                q.popleft()
            if len(q) >= RATE_LIMIT:
                return JSONResponse({"detail": "Rate limit exceeded."}, status_code=429)
            q.append(now)
        return await call_next(request)
