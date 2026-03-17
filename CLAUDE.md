# Local RAG Application

## Project
Local Retrieval-Augmented Generation app for PDF Q&A. Streamlit frontend, Qdrant vector DB, Ollama LLM/embeddings, LangChain orchestration.

## Stack
- Python 3.11, Streamlit, LangChain, Qdrant, Ollama
- LLM: llama3 | Embeddings: nomic-embed-text
- All services run via Docker Compose

## Commands
- `docker compose up --build` — start all services
- `docker compose down` — stop all services
- App: http://localhost:8501 | Qdrant dashboard: http://localhost:6333/dashboard

## Code Style
- Keep UI jargon-free — no technical terms (RAG, LLM, vector, chunk, embedding)
- Target audience: older adults (40-70+), large fonts, high contrast, linear flow
- Comments explain metadata filtering and retrieval logic
- Simple, readable Python — no over-engineering
