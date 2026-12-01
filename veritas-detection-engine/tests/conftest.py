import os

# Tests must never call a real LLM or database: slow, non-deterministic, environment-dependent.
os.environ.setdefault("VERITAS_LLM", "off")
os.environ.setdefault("VERITAS_CACHE", "off")
