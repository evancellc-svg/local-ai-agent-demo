# Local-First AI Agent Demo

A small, runnable demo of a local-first AI agent: it answers questions about a
set of local documents by searching them (semantic search), reading the
matches, and writing a note with what it found. No cloud calls, no API keys,
no real data.

- **Chat + embeddings:** [Ollama](https://ollama.com) running locally
  (`qwen3:4b` for chat, `nomic-embed-text` for embeddings by default).
- **Vector store:** [Qdrant](https://qdrant.tech) in local mode — no server,
  the index lives in `.qdrant/` next to the code.
- **Agent loop:** a plain, readable ReAct-style loop. The model asks for tools
  by emitting a JSON block; the loop runs the tool, feeds the result back,
  and repeats (max 6 steps). No framework, no hidden magic — the whole loop
  fits in one file (`agent.py`).

This is a portfolio demo, written clean-room for that purpose. It is not a
product and not a trading tool.

## Quickstart (about 5 minutes)

Prereqs: Python 3.10+, [Ollama](https://ollama.com) running locally.

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ingest.py            # chunk + embed the sample docs into Qdrant
python agent.py "What is the warranty on the Helio-1?"
```

Sample session (real output on a local machine, local Ollama `qwen3:4b` +
`nomic-embed-text`, Nov 19, 2026):

```text
$ python ingest.py
  getting-started: 2 chunks
  pricing: 2 chunks
  product-overview: 2 chunks
  support-policy: 2 chunks
Ingested 8 chunks from 4 docs into 'demo_docs'.

$ python agent.py "What is the warranty on the Helio-1?"
[retrieval] 3 chunks: support-policy, product-overview, pricing
The Helio-1 comes with a 2-year limited warranty covering parts and
labor for manufacturing defects. An optional third year of warranty
coverage can be added at purchase for $99 (or $149 if added later
within the first year). This information is sourced from the
support-policy and product-overview documents.

$ python agent.py "How much does the Pro tier cost per month, and what
do I get for it? Save a short summary as pricing-summary.md"
[retrieval] 3 chunks: pricing, pricing, product-overview
[step 1] tool: write_note {"filename": "pricing-summary.md", ...}
[step 1]   -> Wrote notes/pricing-summary.md (258 chars).
The Pro tier costs $49 per month. It includes all Plus features
(Starter + cloud voice processing, priority support, monthly updates),
multi-user profiles, advanced automation routines, and a dedicated
support line with a 4-hour response target during business hours.
```

## Design notes

- **Retrieval-first, not tools-only.** The first live run let the model
  answer without any tool call — and it hallucinated a $15 Pro tier
  (the real price is $49) with invented features. So the agent now
  seeds the top-3 search results into the first message before the
  model writes anything, and the prompt orders tool calls before the
  final answer. The tool loop still handles follow-ups (`read_doc`,
  `write_note`, deeper searches). Small models need the guardrail;
  the transcript above is the proof it works.
- **One Qdrant client per process.** Local mode takes an exclusive
  lock on the storage folder, so `tools.py` keeps a singleton; a
  second client in the same process fails with `AlreadyLocked`. The
  client is also closed explicitly at exit, which keeps shutdown
  output clean.
- **Proxy-env quirk.** Some httpx versions crash at import when
  `no_proxy` contains bracketed IPv6 literals (e.g. `[::1]`).
  `config.py` strips those entries before anything imports httpx;
  `localhost` and `127.0.0.1` stay covered.

## Tools

| Tool | What it does |
| --- | --- |
| `search_docs(query, top_k=3)` | Semantic search over the ingested docs; returns matching chunks with doc ids and scores. |
| `read_doc(doc_id)` | Reads a full document back, chunk by chunk, in order. |
| `list_docs()` | Lists the documents in the store. |
| `write_note(filename, content)` | Writes a note under `notes/` (created on demand). |

## Files

| File | Purpose |
| --- | --- |
| `agent.py` | The agent loop: prompt, tool-call parsing, step budget, transcript. |
| `tools.py` | Chunking, embeddings, Qdrant access, and the four tools. |
| `ingest.py` | Reads `sample_docs/*.md`, chunks + embeds them into Qdrant. |
| `config.py` | Defaults and env overrides (`OLLAMA_HOST`, `CHAT_MODEL`, `EMBED_MODEL`, `QDRANT_PATH`). |
| `sample_docs/` | Four short fictional docs about a fictional company (Northwind Robotics). |
| `tests/` | Tests for chunking, tool-call parsing, and Qdrant round-trip (no LLM needed). |

## Example session

<!-- See "Sample session" above — real transcript from the Nov 19, 2026 live run. -->

## What this demo deliberately does NOT contain

- No API keys, no `.env`, no cloud calls of any kind. Everything runs on
  `localhost`.
- No real data. The sample docs are fictional; swap in your own `.md` files
  and re-run `ingest.py`.
- No trading, finance, or advice of any kind. This is a document Q&A demo.

## Verified

- [x] `pytest` passes (chunking, parsing, Qdrant round-trip — no LLM needed): 8/8.
- [x] Live run against local Ollama completed Nov 19, 2026; transcript in
      [sample session](#sample-session) above. Two asks, both correct and
      cited; the second wrote its note via `write_note` before answering.

## License

MIT — see `LICENSE`.
