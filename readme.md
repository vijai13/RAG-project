# RAG System for Research Papers

A retrieval-augmented generation (RAG) system that answers questions about 
research papers using semantic search and LLM-based generation.

## How it works

1. **Ingest**: PDF is loaded and split into overlapping text chunks (LangChain)
2. **Embed**: Each chunk is converted into a vector using sentence-transformers
3. **Retrieve**: FAISS finds the most semantically relevant chunks for a given question
4. **Generate**: Retrieved chunks + question are sent to OpenAI (gpt-4o-mini) to produce a grounded answer

## Tech stack
- LangChain (document loading, chunking)
- sentence-transformers (embeddings, runs locally, free)
- FAISS (vector similarity search)
- OpenAI API (answer generation)
- FastAPI (serving the system as an API)

## Setup

1. Clone this repo
2. Create a virtual environment and activate it
3. `pip install -r requirement.txt`
4. Create a `.env` file with: `OPENAI_API_KEY=your-key-here`
5. Place a PDF in the `Data/` folder
6. Run: `uvicorn api:app --reload`
7. Visit `http://127.0.0.1:8000/docs` to try it

## Example
**Question:** "What is multi-head attention?"
**Answer:** [paste one of your actual answers here]

## Limitations
- Currently supports a single PDF at a time
- PDF text extraction can produce imperfect results for multi-column layouts
- No conversation memory — each question is independent

## Possible future improvements
- Source citation (page numbers)
- Support for multiple documents
- Alternative vector store (ChromaDB)