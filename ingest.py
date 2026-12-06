"""Ingest sample_docs/*.md into the local Qdrant index.

Reads every .md file, chunks it, embeds the chunks with local Ollama,
and stores them. Re-running re-creates the collection, so ingest is
idempotent.
"""

import glob
import os

import config
from tools import chunk_text, close_qdrant, embed_texts, get_qdrant, upsert_chunks


def main():
    files = sorted(glob.glob(os.path.join(config.DOCS_DIR, "*.md")))
    if not files:
        print(f"No .md files in {config.DOCS_DIR}/ — nothing to ingest.")
        return 1
    client = get_qdrant()
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    total = 0
    for path in files:
        doc_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            text = f.read()
        title = text.splitlines()[0].lstrip("# ").strip() if text else doc_id
        chunks = chunk_text(text)
        vectors = embed_texts(chunks)
        n = upsert_chunks(doc_id, title, chunks, vectors)
        total += n
        print(f"  {doc_id}: {n} chunks")
    print(f"Ingested {total} chunks from {len(files)} docs into '{config.COLLECTION}'.")
    close_qdrant()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
