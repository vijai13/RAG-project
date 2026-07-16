import faiss
import numpy as np

def build_vector_store(embeddings):
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    return index

def search(index,chunks,query_embedding,k=3):
    distance,indices = index.search(np.array([query_embedding]).astype("float32"),k)
    return [chunks[i] for i in indices[0]]

