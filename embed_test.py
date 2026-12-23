from sentence_transformers import SentenceTransformer
import numpy as np


model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How do I get my money back?",
    "Refund policy: return are accepted within 30 days.",
    "The volcano erupted last night.",
    "How much money will I get back?",
    "Do people forget their name easily?"
]

embedding =model.encode(sentences)

# print(embedding.shape)
# print(embedding.dtype)

# similarities = model.similarity(embedding,embedding)
# print(similarities)

print(embedding[0])