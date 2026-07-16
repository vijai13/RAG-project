from fastapi import FastAPI
from pydantic import BaseModel
from src.ingest import load_pdf, chunk_text
from src.embed import embed_chunks, model
from src.retrieve import build_vector_store, search
from src.generate import generate_answer

app = FastAPI()

text = load_pdf("E:\\RAG_project\\Data\\Attention_is_all_you_need.pdf")
chunks = chunk_text(text)
embeddings = embed_chunks(chunks)
index = build_vector_store(embeddings)

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Question):
    query_embedding = model.encode(q.question)
    retrieved = search(index, chunks, query_embedding, k=3)
    answer = generate_answer(q.question, retrieved)
    return {"answer": answer}