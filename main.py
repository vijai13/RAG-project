from src.ingest import load_pdf, chunk_text
from src.embed import embed_chunks, model
from src.retrieve import build_vector_store, search
from src.generate import generate_answer

if __name__ == "__main__":
    text = load_pdf("Data/Attention_is_all_you_need.pdf")
    chunks = chunk_text(text)
    print(f"Loaded {len(chunks)} chunks")

    embeddings = embed_chunks(chunks)
    index = build_vector_store(embeddings)
    print("Vector store built")

    query = "What is multi-head attention?"
    query_embedding = model.encode(query)
    retrieved = search(index, chunks, query_embedding, k=3)

    answer = generate_answer(query, retrieved)
    print(f"\nQuestion: {query}")
    print(f"Answer: {answer}")