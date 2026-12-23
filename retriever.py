import numpy as np

from embedder import embed_query, load_model
from indexer import load_index


def retrieve(
    query: str,
    embeddings: np.ndarray,
    chunks: list[dict],
    model=None,
    top_k: int = 3,
    min_score: float | None = None,
) -> list[dict]:
    """Return the top-k most similar chunks for a query, sorted by score desc."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks."
        )
    if not chunks:
        return []

    query_vec = embed_query(query, model=model)
    # Both embeddings and query_vec are L2-normalized, so dot product == cosine similarity.
    scores = embeddings @ query_vec

    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if min_score is not None and score < min_score:
            continue
        results.append({"score": score, **chunks[idx]})

    return results


def format_results(results: list[dict], preview_chars: int = 200) -> str:
    """Format retrieved chunks with scores and page citations."""
    if not results:
        return "No matching chunks found."

    lines = []
    for rank, r in enumerate(results, start=1):
        snippet = r["text"][:preview_chars].replace("\n", " ")
        if len(r["text"]) > preview_chars:
            snippet += "..."
        lines.append(
            f"{rank}. [score={r['score']:.4f}] {r['file']} p.{r['page']} (chunk {r['chunk_id']})\n"
            f"   {snippet}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    embeddings, chunks = load_index()
    model = load_model()

    test_queries = [
        "How long can I borrow a portable power meter?",
        "When is the computer room used for Data Saturdays?",
        "How do volcanoes erupt?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        hits = retrieve(q, embeddings, chunks, model=model, top_k=2)
        print(format_results(hits))
