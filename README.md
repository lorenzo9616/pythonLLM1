# Your Document Assistant — Local PDF Question-Answering App

A simple, fully local application that lets you upload PDF documents and ask questions about them using AI — all running on your own computer. No data ever leaves your machine.

## What It Does

1. **Drop PDFs** — Place files in the `pdf/` folder or upload through the browser
2. **Select documents** — Choose which files the assistant should read
3. **Ask questions** — Get answers drawn directly from your selected documents

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Frontend | Streamlit | Web-based user interface |
| Vector Database | Qdrant | Stores and searches document content |
| AI Models | Ollama (llama3 + nomic-embed-text) | Understands questions and generates answers |
| Orchestration | LangChain (LCEL) | Connects all components together |

Everything runs locally via Docker — no API keys, no cloud services, no internet required after setup.

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| RAM | 8 GB | 16 GB+ |
| Disk | 10 GB free | 20 GB free |
| CPU | 4 cores | 8+ cores |
| GPU | Not required | NVIDIA GPU speeds up responses significantly |

> **Note:** The llama3 model is ~4.7 GB. First-time setup downloads ~6 GB total.

## Setup & Installation

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- Git (to clone this repository)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd pythonLLM1
```

### Step 2: Start All Services

```bash
docker compose up --build -d
```

This starts three services:
- **Qdrant** (vector database) on port 6333
- **Ollama** (AI models) on port 11434
- **Streamlit app** (user interface) on port 8501

### Step 3: Pull the Required AI Models

Run once after first startup:

```bash
# Language model (~4.7 GB)
docker compose exec ollama ollama pull llama3

# Embedding model (~274 MB)
docker compose exec ollama ollama pull nomic-embed-text
```

> Models are stored in a Docker volume and persist across restarts.

### Step 4: Open the App

```
http://localhost:8501
```

## Usage

### Adding Documents

**Option A — Folder drop (recommended):**
Copy any PDF into the `pdf/` folder in this directory. Refresh the app and it loads automatically.

**Option B — Upload:**
Use the file uploader in Step 1 of the app.

### Asking Questions

1. Select which documents to search (Step 2)
2. Type your question in the chat box (Step 3)
3. The assistant answers using only your selected documents and shows which file(s) the answer came from

## Stopping the App

```bash
docker compose down
```

To also delete all stored documents and models:

```bash
docker compose down -v
```

## GPU Support (Optional)

For faster responses with an NVIDIA GPU:

1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
2. Uncomment the GPU section in `docker-compose.yml` under the `ollama` service
3. Restart: `docker compose up -d`

## LangChain Architecture

This app uses modern LangChain (LCEL-based) throughout:

| Component | What it does |
|-----------|-------------|
| `SemanticChunker` | Splits PDFs at meaning boundaries instead of fixed character counts |
| `MultiQueryRetriever` | Generates multiple phrasings of each question to improve search recall |
| `create_history_aware_retriever` | Reformulates questions using chat history before searching |
| `create_retrieval_chain` (LCEL) | Composes retrieval + answer generation (replaces legacy chain) |
| `RunnableWithMessageHistory` | Manages conversation memory automatically |
| `ChatOllama` | Uses Ollama's chat interface for proper system prompts and roles |

See `scope.md` for full architecture details.

## Developer Notes

- **Qdrant Dashboard:** `http://localhost:6333/dashboard`
- **Metadata filtering:** Each chunk stores `source_filename`. Qdrant `MatchAny` filters restrict search to user-selected documents.
- **PDF folder:** `./pdf/` on the host maps to `/app/pdf` inside the container

## Project Structure

```
├── app.py               # Streamlit app + LangChain LCEL orchestration
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container for the Streamlit app
├── docker-compose.yml   # Orchestrates all services
├── pdf/                 # Drop PDFs here — auto-loaded on startup
├── scope.md             # Architecture and feature scope
├── CLAUDE.md            # Project context for Claude Code
└── README.md            # This file
```
