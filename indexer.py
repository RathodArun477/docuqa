import argparse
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


def resolve_pdf_paths(paths: list[str]) -> list[str]:
    """Expand file/directory inputs into a sorted list of PDF file paths."""
    pdf_files: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            for entry in sorted(os.listdir(path)):
                full_path = os.path.join(path, entry)
                if os.path.isfile(full_path) and entry.lower().endswith(".pdf"):
                    pdf_files.append(full_path)
        elif os.path.isfile(path):
            pdf_files.append(path)
        else:
            raise FileNotFoundError(f"Path not found: {path}")

    if not pdf_files:
        raise ValueError("No PDF files found in the provided path(s).")

    return pdf_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and save a vector index from one or more PDFs.")
    parser.add_argument(
        "pdfs",
        nargs="*",
        default=["data/sample.pdf"],
        help="PDF file(s) or directory paths to index (default: data/sample.pdf).",
    )
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX_DIR,
        help=f"Output index directory (default: {DEFAULT_INDEX_DIR}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Words per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Overlapping words between chunks (default: {DEFAULT_OVERLAP}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pdf_files = resolve_pdf_paths(args.pdfs)
    embeddings, chunks = build_index(
        pdf_files,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    save_index(embeddings, chunks, index_dir=args.index)

    loaded_embeddings, loaded_chunks = load_index(index_dir=args.index)
    print(f"Indexed {len(pdf_files)} PDF(s) into '{args.index}/'")
    print(f"Embeddings shape: {loaded_embeddings.shape}, dtype: {loaded_embeddings.dtype}")
    print(f"Chunks count: {len(loaded_chunks)}")
    print(f"Sample metadata: id={loaded_chunks[0]['chunk_id']}, file={loaded_chunks[0]['file']}, page={loaded_chunks[0]['page']}")
