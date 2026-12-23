from sentence_transformers import SentenceTransformer
import numpy as np


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How do I get my money back?",
    "Refund policy: return are accepted within 30 days.",
    "The volcano erupted last night.",
    "How much money will I get back?",
    "Do people forget their name easily?"
]

embedding = model.encode(sentences)

print(embedding.shape)
print(embedding.dtype)

similarities = model.similarity(embedding, embedding)
print(similarities)

print(f"\nNumPy cosine(0, 1): {cosine_similarity(embedding[0], embedding[1]):.4f}")
print(f"Vector norms (first 2): {np.linalg.norm(embedding[0]):.4f}, {np.linalg.norm(embedding[1]):.4f}")
print(f"Plain dot(0, 1): {np.dot(embedding[0], embedding[1]):.4f}")