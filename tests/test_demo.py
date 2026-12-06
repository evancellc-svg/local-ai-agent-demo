"""Tests for the local-first agent demo. No LLM needed.

Covers: chunking, tool-call parsing, and a Qdrant round-trip with
synthetic vectors (in-memory client — no server, no Ollama).
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import parse_tool_call  # noqa: E402
from tools import chunk_text  # noqa: E402


def test_chunk_short_text_is_one_chunk():
    assert chunk_text("hello world") == ["hello world"]


def test_chunk_empty_text_is_empty():
    assert chunk_text("   ") == []


def test_chunk_covers_all_text():
    text = "word " * 500  # 2500 chars, forces several chunks
    chunks = chunk_text(text, size=800, overlap=120)
    assert len(chunks) > 1
    # Every chunk is non-empty and within the size bound.
    assert all(0 < len(c) <= 800 for c in chunks)
    # The first chunk starts at the start, the last ends at the end.
    assert chunks[0].startswith("word")
    assert chunks[-1].endswith("word")
    # No chunk boundary loses text: joined without overlap, the words
    # are all present in order.
    assert " ".join(chunks).count("word") >= 500


def test_parse_tool_call_valid():
    text = (
        'Let me search.\n```json\n'
        '{"tool": "search_docs", "args": {"query": "warranty"}}\n```'
    )
    assert parse_tool_call(text) == ("search_docs", {"query": "warranty"})


def test_parse_tool_call_plain_answer_is_none():
    assert parse_tool_call("The warranty is 2 years.") is None


def test_parse_tool_call_malformed_json_is_none():
    assert parse_tool_call('```json\n{"tool": "search_docs",\n```') is None


def test_parse_tool_call_missing_tool_is_none():
    assert parse_tool_call('```json\n{"args": {}}\n```') is None


def test_qdrant_roundtrip_in_memory():
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    rng = random.Random(7)
    dim = 8
    client = QdrantClient(":memory:")
    client.create_collection(
        "t", vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
    )
    target = [rng.uniform(-1, 1) for _ in range(dim)]
    points = [
        PointStruct(id=1, vector=target, payload={"doc_id": "a", "chunk": "warranty two years"}),
        PointStruct(id=2, vector=[rng.uniform(-1, 1) for _ in range(dim)], payload={"doc_id": "b", "chunk": "pricing pro tier"}),
    ]
    client.upsert("t", points)
    hits = client.query_points("t", query=target, limit=1).points
    assert len(hits) == 1
    assert hits[0].payload["doc_id"] == "a"
