import argparse
import json
import sys
import urllib.error
import urllib.request

from embedder import load_model
from collections.abc import Callable
from indexer import DEFAULT_INDEX_DIR, load_index
from retriever import format_results, retrieve

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_LLM_MODEL = "qwen2.5:3b"
DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.25

SYSTEM_PROMPT = (
    "You are a helpful document Q&A assistant. "
    "Answer the user's question ONLY using the provided context excerpts. "
    "Cite the source number(s) like [Source 1] next to the facts you use. "
    "If the context does not contain the answer, say: "
    "\"I don't have enough information in the provided documents to answer that.\""
)


def build_prompt(question: str, results: list[dict]) -> str:
    """Combine retrieved chunks with source labels into a grounded user prompt."""
    context_blocks = []
    for i, r in enumerate(results, start=1):
        header = f"[Source {i}: {r['file']}, p.{r['page']}]"
        context_blocks.append(f"{header}\n{r['text']}")

    context = "\n\n".join(context_blocks)
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def ask_ollama(
    prompt: str,
    model: str = DEFAULT_LLM_MODEL,
    url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 120,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Send a grounded chat prompt to a local Ollama server and return the reply."""
    payload = {
        "model": model,
        "stream": stream,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not stream:
                data = json.loads(resp.read().decode("utf-8"))
                return data["message"]["content"].strip()

            parts: list[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    parts.append(token)
                    if on_token is not None:
                        on_token(token)
                if chunk.get("done"):
                    break
            return "".join(parts).strip()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {e.code} for model '{model}': {body}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not connect to Ollama at {url}. "
            f"Make sure Ollama is running (`ollama serve`) and model '{model}' is pulled (`ollama pull {model}`)."
        ) from e


def answer_question(
    question: str,
    embeddings,
    chunks: list[dict],
    embed_model=None,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> dict:
    """Run full RAG: retrieve -> threshold check -> prompt -> local LLM answer."""
    results = retrieve(
        question,
        embeddings,
        chunks,
        model=embed_model,
        top_k=top_k,
        min_score=min_score,
    )

    if not results:
        return {
            "answer": "I couldn't find relevant information in the indexed documents.",
            "sources": [],
            "prompt": "",
        }

    prompt = build_prompt(question, results)
    answer = ask_ollama(
        prompt,
        model=llm_model,
        url=ollama_url,
        stream=stream,
        on_token=on_token,
    )
    return {"answer": answer, "sources": results, "prompt": prompt}


def print_response(
    response: dict,
    show_sources: bool = True,
    show_prompt: bool = False,
    streamed: bool = False,
) -> None:
    if show_prompt and response["prompt"]:
        print("\n--- Prompt ---")
        print(response["prompt"])
        print("--------------")

    if not streamed:
        print(f"\nAnswer:\n{response['answer']}")
    else:
        print()

    if show_sources and response["sources"]:
        print("\nSources:")
        print(format_results(response["sources"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask questions against your indexed PDFs using a local Ollama LLM.")
    parser.add_argument("question", nargs="?", help="Question to ask. Omit for interactive mode.")
    parser.add_argument("--index", default=DEFAULT_INDEX_DIR, help=f"Index directory (default: {DEFAULT_INDEX_DIR})")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help=f"Ollama model name (default: {DEFAULT_LLM_MODEL})")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help=f"Ollama chat API URL (default: {DEFAULT_OLLAMA_URL})")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Chunks to retrieve (default: {DEFAULT_TOP_K})")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help=f"Minimum cosine similarity (default: {DEFAULT_MIN_SCORE})")
    parser.add_argument("--no-sources", action="store_true", help="Hide source excerpts in output.")
    parser.add_argument("--no-stream", action="store_true", help="Wait for the full response before printing.")
    parser.add_argument("--show-prompt", action="store_true", help="Print the grounded prompt sent to Ollama.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embeddings, chunks = load_index(args.index)
    embed_model = load_model()
    use_stream = not args.no_stream

    def handle(q: str) -> None:
        header_printed = False

        def on_token(token: str) -> None:
            nonlocal header_printed
            if not header_printed:
                print("\nAnswer:")
                header_printed = True
            print(token, end="", flush=True)

        resp = answer_question(
            q,
            embeddings,
            chunks,
            embed_model=embed_model,
            llm_model=args.llm_model,
            ollama_url=args.ollama_url,
            top_k=args.top_k,
            min_score=args.min_score,
            stream=use_stream,
            on_token=on_token if use_stream else None,
        )
        print_response(
            resp,
            show_sources=not args.no_sources,
            show_prompt=args.show_prompt,
            streamed=header_printed,
        )

    if args.question:
        try:
            handle(args.question)
        except (RuntimeError, ValueError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    print("DocuQA interactive mode (type 'exit' or 'quit' to stop).")
    while True:
        try:
            q = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        try:
            handle(q)
        except (RuntimeError, ValueError) as e:
            print(f"\nError: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
