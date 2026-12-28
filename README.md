# RAG PDF Chatbot

A chatbot that answers questions from an uploaded PDF using Retrieval-Augmented Generation (RAG). It answers only from the PDF and shows source page numbers.

## How it works

1. PDF is loaded page by page with PyPDFLoader
2. Text is split into chunks of 1000 characters with 200 overlap
3. Chunks are converted to embeddings using all-MiniLM-L6-v2
4. Embeddings are stored in ChromaDB with page number metadata
5. For a question, top 3 similar chunks are retrieved
6. Groq LLM answers using only the retrieved context

## Tech stack

- Python, LangChain, Streamlit
- ChromaDB for vector storage
- HuggingFace sentence-transformers for embeddings
- Groq API for LLM generation

## Run locally

```bash
pip install -r requirements.txt