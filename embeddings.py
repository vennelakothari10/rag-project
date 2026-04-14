from sentence_transformers import SentenceTransformer
import numpy as np
from loader import load_all_data

model = SentenceTransformer("all-MiniLM-L6-v2")

def build_embeddings():
    data = load_all_data()

    texts = [d["content"] for d in data]

    embeddings = model.encode(texts, normalize_embeddings=True)

    return np.array(embeddings), data


if __name__ == "__main__":
    emb, data = build_embeddings()
    print("Embeddings:", emb.shape)