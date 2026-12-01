import os

# Tests must never call a real LLM: it is slow and non-deterministic.
os.environ.setdefault("VERITAS_LLM", "off")
