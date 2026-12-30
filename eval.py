import argparse
import json
import sys

from embedder import load_model
from indexer import DEFAULT_INDEX_DIR, load_index
from qa import DEFAULT_LLM_MODEL, DEFAULT_MIN_SCORE, DEFAULT_OLLAMA_URL, DEFAULT_TOP_K, answer_question
from retriever import retrieve


def evaluate_retrieval(
    cases: list[dict],
    embeddings,
    chunks: list[dict],
    embed_model,
    top_k: int,
    min_score: float,
) -> tuple[int, int]:
    """Evaluate retrieval page hit rate and out-of-scope rejection."""
    passed = 0
    total = len(cases)

    print(f"Running retrieval evaluation ({total} cases, top_k={top_k}, min_score={min_score})...\n")
    for idx, case in enumerate(cases, start=1):
        q = case["question"]
        expect_answerable = case.get("expect_answerable", True)
        expected_pages = set(case.get("expected_pages", []))
        hits = retrieve(q, embeddings, chunks, model=embed_model, top_k=top_k, min_score=min_score)

        if expect_answerable:
            hit_pages = [h["page"] for h in hits]
            ok = bool(expected_pages.intersection(hit_pages))
            detail = f"pages={hit_pages}, expected any of {sorted(expected_pages)}"
        else:
            ok = len(hits) == 0
            top_score = f"{hits[0]['score']:.4f}" if hits else "none"
            detail = f"rejected={ok}, top_score={top_score}"

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"{idx:2d}. [{status}] {q}\n    -> {detail}")

    print(f"\nRetrieval score: {passed}/{total} ({(passed / total * 100):.1f}%)")
    return passed, total


def evaluate_llm(
    cases: list[dict],
    embeddings,
    chunks: list[dict],
    embed_model,
    llm_model: str,
    ollama_url: str,
    top_k: int,
    min_score: float,
) -> tuple[int, int]:
    """Evaluate end-to-end RAG answers using keyword checks and source citations."""
    passed = 0
    total = len(cases)

    print(f"\nRunning end-to-end LLM evaluation ({total} cases, model={llm_model})...\n")
    for idx, case in enumerate(cases, start=1):
        q = case["question"]
        expect_answerable = case.get("expect_answerable", True)
        expected_keywords = [kw.lower() for kw in case.get("expected_keywords", [])]

        resp = answer_question(
            q,
            embeddings,
            chunks,
            embed_model=embed_model,
            llm_model=llm_model,
            ollama_url=ollama_url,
            top_k=top_k,
            min_score=min_score,
        )
        ans_lower = resp["answer"].lower()

        if expect_answerable:
            kw_ok = all(kw in ans_lower for kw in expected_keywords)
            has_cite = "[source " in ans_lower
            ok = kw_ok and has_cite
            detail = f"keywords_ok={kw_ok}, cited={has_cite}"
        else:
            ok = (not resp["sources"]) or ("don't have enough information" in ans_lower) or ("couldn't find relevant" in ans_lower)
            detail = f"abstained={ok}"

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"{idx:2d}. [{status}] {q}\n    -> {detail}\n    -> {resp['answer']}")

    print(f"\nLLM score: {passed}/{total} ({(passed / total * 100):.1f}%)")
    return passed, total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DocuQA retrieval and optional LLM answers.")
    parser.add_argument("--questions", default="eval_questions.json", help="Path to evaluation JSON file.")
    parser.add_argument("--index", default=DEFAULT_INDEX_DIR, help=f"Index directory (default: {DEFAULT_INDEX_DIR}).")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Chunks to retrieve (default: {DEFAULT_TOP_K}).")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help=f"Minimum cosine similarity (default: {DEFAULT_MIN_SCORE}).")
    parser.add_argument("--with-llm", action="store_true", help="Also run end-to-end answer checks via Ollama.")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help=f"Ollama model name (default: {DEFAULT_LLM_MODEL}).")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help=f"Ollama chat API URL (default: {DEFAULT_OLLAMA_URL}).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.questions, "r", encoding="utf-8") as f:
        cases = json.load(f)

    if not cases:
        print("Error: evaluation file contains no questions.", file=sys.stderr)
        sys.exit(1)

    embeddings, chunks = load_index(args.index)
    embed_model = load_model()

    r_passed, r_total = evaluate_retrieval(
        cases, embeddings, chunks, embed_model, top_k=args.top_k, min_score=args.min_score
    )
    ok = r_passed == r_total

    if args.with_llm:
        try:
            l_passed, l_total = evaluate_llm(
                cases,
                embeddings,
                chunks,
                embed_model,
                llm_model=args.llm_model,
                ollama_url=args.ollama_url,
                top_k=args.top_k,
                min_score=args.min_score,
            )
            ok = ok and (l_passed == l_total)
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
