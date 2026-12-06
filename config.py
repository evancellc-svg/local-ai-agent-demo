"""Defaults and env overrides for the local-first agent demo.

Everything runs against localhost Ollama and a local Qdrant index.
No keys, no cloud.
"""

import os

# Quirk: some httpx versions crash at import when no_proxy contains
# bracketed IPv6 literals (e.g. "[::1]") — "Invalid port: ':1]'". Ollama
# is always on localhost here, so drop the bracketed entries before
# anything imports httpx (via the ollama package). Harmless elsewhere:
# localhost and 127.0.0.1 stay in the list.
for _var in ("no_proxy", "NO_PROXY"):
    _val = os.environ.get(_var)
    if _val and "[" in _val:
        os.environ[_var] = ",".join(
            part for part in _val.split(",") if not part.strip().startswith("[")
        )

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:4b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# Qdrant local-mode path (a directory next to the code; created on ingest).
QDRANT_PATH = os.environ.get("QDRANT_PATH", ".qdrant")
COLLECTION = "demo_docs"

# nomic-embed-text produces 768-dim vectors.
EMBED_DIM = int(os.environ.get("EMBED_DIM", "768"))

# Agent loop guardrails.
MAX_STEPS = 6
TOP_K = 3

# Chunking for ingest.
CHUNK_CHARS = 800
CHUNK_OVERLAP = 120

DOCS_DIR = os.environ.get("DOCS_DIR", "sample_docs")
NOTES_DIR = os.environ.get("NOTES_DIR", "notes")
