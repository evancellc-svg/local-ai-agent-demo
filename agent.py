"""Local-first agent: ask a question, it searches local docs and answers.

Loop (ReAct-style, no framework):
  1. Send the conversation to the local chat model.
  2. If the reply contains a ```json tool-call block, run that tool,
     append the result, and go again (max MAX_STEPS tool steps).
  3. Otherwise the reply is the final answer.

Usage:
    python agent.py "What is the warranty on the Helio-1?"
    python agent.py --model qwen3:4b "How much does the Pro tier cost?"
"""

import argparse
import json
import re
import sys

import config  # first: it sanitizes proxy env before httpx is imported

import ollama

from tools import close_qdrant, run_tool, tool_specs_text

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the
documents in a local store. You have these tools:

{tools}

The first message already contains the top search results for the
question ("Retrieved context"). Treat those chunks — and anything you
read with read_doc — as your ONLY source of facts.

To use a tool, reply with ONLY a fenced json block, nothing else:

```json
{{"tool": "search_docs", "args": {{"query": "warranty Helio-1"}}}}
```

Rules:
- Gather with tools FIRST, then answer. If the retrieved context is
  thin, search again or read the best document with read_doc before
  concluding. Never answer from memory when the documents are silent.
- If the user asked you to save a summary or a note, call write_note
  with a plain filename like "summary.md" BEFORE giving your final
  answer.
- Answer from the tool results, and say which document the facts came from.
- If the documents do not contain the answer, say so plainly. Never invent
  a fact, a price, or a date.
- When you have the answer, reply with the answer directly (no json block).
"""

TOOL_CALL_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tool_call(text):
    """Extract a {"tool": ..., "args": {...}} dict, or None.

    Returns (name, args) on success, None when the text holds no valid
    tool call. A malformed block is treated as no tool call, never as
    an exception — the loop then treats the text as the final answer.
    """
    match = TOOL_CALL_RE.search(text or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "tool" not in data:
        return None
    args = data.get("args") or {}
    if not isinstance(args, dict):
        return None
    return data["tool"], args


def ask(question, model=None, verbose=True):
    model = model or config.CHAT_MODEL
    client = ollama.Client(host=config.OLLAMA_HOST)
    system = SYSTEM_PROMPT.format(tools=tool_specs_text())
    # Retrieval-first: small models sometimes skip the tool loop entirely
    # and answer from memory (which hallucinates). Seeding the top
    # search results into the first message guarantees the model sees
    # the real facts before it writes anything. The tool loop below
    # still handles follow-ups (read_doc, write_note, deeper searches).
    try:
        from tools import search_docs

        hits = search_docs(question, top_k=config.TOP_K)
        context = "\n\n".join(
            f"[{h['doc_id']}] {h['chunk']}" for h in hits
        )
        if verbose:
            print(f"[retrieval] {len(hits)} chunks: "
                  + ", ".join(h["doc_id"] for h in hits))
    except Exception as exc:
        context = f"(retrieval failed: {exc})"
    first_user = (
        f"{question}\n\nRetrieved context:\n{context}"
        if context and not context.startswith("(retrieval failed")
        else question
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": first_user},
    ]
    for step in range(1, config.MAX_STEPS + 1):
        resp = client.chat(model=model, messages=messages)
        content = resp["message"]["content"]
        parsed = parse_tool_call(content)
        if parsed is None:
            if verbose:
                print(content)
            return content
        name, args = parsed
        if verbose:
            print(f"[step {step}] tool: {name} {json.dumps(args)}")
        result = run_tool(name, args)
        if verbose:
            preview = result.replace("\n", " ")[:160]
            print(f"[step {step}]   -> {preview}")
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {"role": "user", "content": f"Tool result for {name}:\n{result}"}
        )
    fallback = (
        "I ran out of tool steps before I could answer. "
        "Try a narrower question."
    )
    if verbose:
        print(fallback)
    return fallback


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local-first doc Q&A agent.")
    parser.add_argument("question", nargs="?", help="Question to answer.")
    parser.add_argument("--model", default=None, help="Ollama chat model.")
    args = parser.parse_args(argv)
    if not args.question:
        parser.print_usage(sys.stderr)
        print("example: python agent.py \"What is the warranty on the Helio-1?\"",
              file=sys.stderr)
        return 2
    try:
        ask(args.question, model=args.model)
    finally:
        close_qdrant()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
