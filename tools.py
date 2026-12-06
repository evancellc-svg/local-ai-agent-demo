"""Tools for the local-first agent demo.

Four tools, all local:
  - search_docs: semantic search over the ingested docs (Qdrant).
  - read_doc: read a whole document back, chunk by chunk.
  - list_docs: list what is in the store.
  - write_note: write a note under notes/.

Plus the shared helpers: chunking, Ollama embeddings, Qdrant access.
Nothing here calls the cloud. Nothing here knows about any private system.
"""

import os
import re
import uuid

import config  # first: it sanitizes proxy env before httpx is imported

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


def chunk_text(text, size=config.CHUNK_CHARS, overlap=config.CHUNK_OVERLAP):
    """Split text into overlapping chunks on whitespace boundaries.

    Keeps every character covered exactly once except for the overlap
    regions, which repeat. Short texts return a single chunk.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a word boundary near the end of the window.
            cut = text.rfind(" ", start, end)
            if cut > start + size // 2:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def embed_texts(texts):
    """Embed a list of strings with the local Ollama embedding model."""
    client = ollama.Client(host=config.OLLAMA_HOST)
    out = []
    for text in texts:
        resp = client.embeddings(model=config.EMBED_MODEL, prompt=text)
        out.append(resp["embedding"])
    return out


_CLIENT = None


def get_qdrant():
    """Qdrant in local mode: the index lives in a directory, no server.

    Singleton: local mode takes an exclusive lock on the storage folder,
    so a second client in the same process fails with AlreadyLocked.
    One client per process, reused by every tool call.
    """
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = QdrantClient(path=config.QDRANT_PATH)
    return _CLIENT


def ensure_collection(client):
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            config.COLLECTION,
            vectors_config=VectorParams(
                size=config.EMBED_DIM, distance=Distance.COSINE
            ),
        )


def close_qdrant():
    """Close the singleton client explicitly.

    Without this, the client is finalized during interpreter shutdown and
    qdrant-client logs an ugly (harmless) traceback about sys.meta_path
    being None. Closing explicitly keeps process output clean.
    """
    global _CLIENT
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:
            pass
        _CLIENT = None


def search_docs(query, top_k=config.TOP_K):
    """Semantic search. Returns a list of dicts: doc_id, chunk, score."""
    client = get_qdrant()
    ensure_collection(client)
    vec = embed_texts([query])[0]
    hits = client.query_points(
        config.COLLECTION, query=vec, limit=top_k
    ).points
    return [
        {
            "doc_id": h.payload["doc_id"],
            "title": h.payload.get("title", h.payload["doc_id"]),
            "chunk": h.payload["chunk"],
            "score": round(h.score, 3),
        }
        for h in hits
    ]


def list_docs():
    """List the distinct documents in the store, with chunk counts."""
    client = get_qdrant()
    ensure_collection(client)
    points, _ = client.scroll(config.COLLECTION, limit=1000, with_payload=True)
    counts = {}
    for p in points:
        doc_id = p.payload["doc_id"]
        counts.setdefault(doc_id, {"title": p.payload.get("title", doc_id), "chunks": 0})
        counts[doc_id]["chunks"] += 1
    return [
        {"doc_id": doc_id, "title": v["title"], "chunks": v["chunks"]}
        for doc_id, v in sorted(counts.items())
    ]


def read_doc(doc_id):
    """Read a whole document back, chunks in their original order."""
    client = get_qdrant()
    ensure_collection(client)
    points, _ = client.scroll(config.COLLECTION, limit=1000, with_payload=True)
    chunks = [
        (p.payload["chunk_idx"], p.payload["chunk"])
        for p in points
        if p.payload["doc_id"] == doc_id
    ]
    if not chunks:
        return f"No document with id '{doc_id}' in the store."
    chunks.sort()
    return "\n\n".join(text for _, text in chunks)


def write_note(filename, content):
    """Write a note under notes/. The filename must be a plain name."""
    safe = os.path.basename(filename)
    if not safe or safe.startswith("."):
        return "Refused: filename must be a plain file name."
    os.makedirs(config.NOTES_DIR, exist_ok=True)
    path = os.path.join(config.NOTES_DIR, safe)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {path} ({len(content)} chars)."


TOOLS = {
    "search_docs": {
        "fn": search_docs,
        "spec": 'search_docs(query: str, top_k: int = 3) — semantic search over the docs.',
    },
    "read_doc": {
        "fn": read_doc,
        "spec": "read_doc(doc_id: str) — read a whole document back.",
    },
    "list_docs": {
        "fn": list_docs,
        "spec": "list_docs() — list the documents in the store.",
    },
    "write_note": {
        "fn": write_note,
        "spec": "write_note(filename: str, content: str) — write a note under notes/.",
    },
}


def run_tool(name, args):
    """Dispatch one tool call. Returns a string result for the model."""
    if name not in TOOLS:
        return f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}."
    try:
        result = TOOLS[name]["fn"](**args)
    except TypeError as exc:
        return f"Bad arguments for {name}: {exc}"
    except Exception as exc:  # keep the loop alive; report the failure
        return f"Tool {name} failed: {exc}"
    if isinstance(result, (list, dict)):
        import json

        return json.dumps(result, indent=2)
    return str(result)


def tool_specs_text():
    return "\n".join(f"- {v['spec']}" for v in TOOLS.values())


def upsert_chunks(doc_id, title, chunks, vectors):
    """Store chunk texts + vectors under one doc id."""
    client = get_qdrant()
    ensure_collection(client)
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "doc_id": doc_id,
                "title": title,
                "chunk_idx": i,
                "chunk": chunk,
            },
        )
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(config.COLLECTION, points)
    return len(points)
