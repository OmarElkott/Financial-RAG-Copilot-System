"""Shared test setup.

The tests run without Qdrant, the ML models or a Groq key:
- `retrieval` is replaced by a stub module before `generation` imports it, because the
  real module loads two models and a Qdrant client at import time.
- GROQ_API_KEY gets a dummy value (generation.py raises on import without one); the
  LLM call itself is monkeypatched in each test, so no request ever leaves the machine.
- Langfuse tracing is switched off so test runs don't create traces.
"""

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "test-key-not-real")
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

stub = types.ModuleType("retrieval")
stub.retrieve = lambda query, top_k=10: []  # tests override this with monkeypatch
sys.modules["retrieval"] = stub
