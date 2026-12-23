import json
import os

import numpy as np

from chunker import build_chunks
from embedder import embed_texts, load_model

DEFAULT_INDEX_DIR = "index"
EMBEDDINGS_FILE = "embeddings.npy"
CHUNKS_FILE = "chunks.json"
DEFAULT_CHUNK_SIZE = 150
DEFAULT_OVERLAP = 30


def build_index(
    pdf_paths: str | list[str],
    model=None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> tuple[np.ndarray, list[dict]]:
    """Extract, chunk, and embed one or more PDFs into (embeddings, chunks)."""
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]

    if not pdf_paths:
        raise ValueError("Provide at least one PDF path.")

    chunks: list[dict] = []
    for path in pdf_paths:
        for chunk in build_chunks(path, chunk_size=chunk_size, overlap=overlap):
            chunk["chunk_id"] = len(chunks)
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No text chunks were extracted from the provided PDF(s).")

    if model is None:
        model = load_model()

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts, model=model)
    return embeddings, chunks


def save_index(
    embeddings: np.ndarray,
    chunks: list[dict],
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    """Save embeddings (.npy) and matching chunk metadata (.json) to disk."""
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks."
        )

    os.makedirs(index_dir, exist_ok=True)
    np.save(os.path.join(index_dir, EMBEDDINGS_FILE), embeddings)
    with open(os.path.join(index_dir, CHUNKS_FILE), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)


def load_index(index_dir: str = DEFAULT_INDEX_DIR) -> tuple[np.ndarray, list[dict]]:
    """Load embeddings (.npy) and chunk metadata (.json) from disk."""
    emb_path = os.path.join(index_dir, EMBEDDINGS_FILE)
    chunks_path = os.path.join(index_dir, CHUNKS_FILE)

    if not os.path.isfile(emb_path) or not os.path.isfile(chunks_path):
        raise FileNotFoundError(
            f"Index files not found in '{index_dir}'. Run build_index & save_index first."
        )

    embeddings = np.load(emb_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Corrupt index: {len(embeddings)} embeddings vs {len(chunks)} chunks."
        )

    return embeddings, chunks


if __name__ == "__main__":
    embeddings, chunks = build_index("data/sample.pdf")
    save_index(embeddings, chunks)

    loaded_embeddings, loaded_chunks = load_index()
    print(f"Saved & loaded index from '{DEFAULT_INDEX_DIR}/'")
    print(f"Embeddings shape: {loaded_embeddings.shape}, dtype: {loaded_embeddings.dtype}")
    print(f"Chunks count: {len(loaded_chunks)}")
    print(f"Sample metadata: id={loaded_chunks[0]['chunk_id']}, file={loaded_chunks[0]['file']}, page={loaded_chunks[0]['page']}")
