import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"


def load_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    model: SentenceTransformer | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""
    if not texts:
        raise ValueError("Cannot embed an empty list of texts.")

    if model is None:
        model = load_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32, copy=False)


def embed_query(
    query: str,
    model: SentenceTransformer | None = None,
) -> np.ndarray:
    """Return a single L2-normalized float32 embedding of shape (dim,)."""
    query = query.strip()
    if not query:
        raise ValueError("Query must not be empty.")

    return embed_texts([query], model=model)[0]


if __name__ == "__main__":
    model = load_model()
    vecs = embed_texts(
        [
            "How do I get my money back?",
            "Refund policy: returns are accepted within 30 days.",
            "The volcano erupted last night.",
        ],
        model=model,
    )
    scores = vecs @ vecs[0]
    # print(f"Shape: {vecs.shape}, dtype: {vecs.dtype}")
    # print(f"Scores vs query[0]: {np.round(scores, 4)}")
