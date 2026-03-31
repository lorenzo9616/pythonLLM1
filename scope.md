# Project Scope — Local PDF Document Assistant

## Overview

A fully local, privacy-first PDF question-answering application. Users drop PDF files into a folder or upload them through the browser, then ask questions in plain English. All AI processing runs on the user's own machine — no data leaves the device.

Target audience: non-technical users (40–70+), designed with large fonts, plain language, and a linear 3-step flow.

---

## Architecture

```
Browser (Streamlit UI)
       │
       ▼
  app.py (LangChain LCEL)
   ├── SemanticChunker        — splits PDFs at meaning boundaries
   ├── OllamaEmbeddings       — converts text to vectors
   ├── MultiQueryRetriever    — generates query variants for better recall
   ├── history_aware_retriever — reformulates questions using chat history
   └── create_retrieval_chain — LCEL orchestration (answer generation)
       │                  │
       ▼                  ▼
  Qdrant (vectors)    ChatOllama (llama3)
```

All services run as Docker containers via `docker compose`.

---

## Services

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `app` | Custom (Python 3.11-slim) | 8501 | Streamlit frontend |
| `qdrant` | `qdrant/qdrant:latest` | 6333 / 6334 | Vector database |
| `ollama` | `ollama/ollama:latest` | 11434 | LLM + embeddings |

---

## Features

### PDF Ingestion
- **Folder drop:** Place any `.pdf` into the `./pdf/` folder — auto-loaded on next page refresh
- **File upload:** Upload directly through the browser UI
- Duplicate detection: files already in the library are skipped

### Document Library
- All ingested PDFs stored in Qdrant with `source_filename` metadata
- Per-document filtering: users choose which files the assistant searches

### Question Answering
- Conversational — remembers prior questions in the session
- Grounded answers — only uses content found in selected documents
- Source attribution — shows which document(s) the answer came from

---

## LangChain Improvements (v2 refactor)

### 1. LCEL Chain (`create_retrieval_chain`)
Replaced the deprecated `ConversationalRetrievalChain` with LangChain Expression Language (LCEL). Enables streaming, is composable, and is the supported path going forward.

### 2. `RunnableWithMessageHistory` + `InMemoryChatMessageHistory`
Replaced `ConversationBufferMemory` and a manual parallel list. History is now a single `InMemoryChatMessageHistory` object per session, automatically read and written by the chain. Eliminates dual state.

### 3. `ChatOllama` (from `langchain-ollama`)
Replaced `langchain_community.llms.Ollama` (completion API) with `ChatOllama` (chat API). Enables proper system prompts, message roles, and structured output. Uses the dedicated `langchain-ollama` package.

### 4. `MultiQueryRetriever`
Wraps the base Qdrant retriever. Before each retrieval, the LLM generates 3 alternative phrasings of the user's question, retrieves for all of them, then deduplicates. Significantly improves recall when user phrasing differs from document language.

### 5. `SemanticChunker`
Replaced `RecursiveCharacterTextSplitter` (fixed 1000-char chunks). `SemanticChunker` embeds each sentence and splits where semantic similarity drops — keeping related ideas together. Produces more coherent chunks and improves retrieval quality.

---

## File Structure

```
pythonLLM1/
├── app.py               # Streamlit app + LangChain orchestration
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container for the Streamlit app
├── docker-compose.yml   # Orchestrates all three services
├── pdf/                 # Drop PDFs here — auto-ingested on startup
├── scope.md             # This file
├── README.md            # Setup and usage guide
└── CLAUDE.md            # Project context for Claude Code
```

---

## Out of Scope

- Multi-user / authentication
- Cloud deployment
- Non-PDF document formats (Word, PowerPoint, etc.)
- Persistent chat history across browser sessions
- Model fine-tuning
