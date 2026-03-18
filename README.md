# Your Document Assistant — Local PDF Question-Answering App

A simple, fully local application that lets you upload PDF documents and ask questions about them using AI — all running on your own computer. No data ever leaves your machine.

## What It Does

1. **Upload PDFs** — Add documents to your personal digital library
2. **Select documents** — Choose which files the assistant should read
3. **Ask questions** — Get answers drawn directly from your selected documents

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Frontend | Streamlit | Web-based user interface |
| Vector Database | Qdrant | Stores and searches document content |
| AI Models | Ollama (llama3 + nomic-embed-text) | Understands questions and generates answers |
| Orchestration | LangChain | Connects all components together |
| Observability | Arize Phoenix | Traces and visualizes AI operations |

Everything runs locally via Docker — no API keys, no cloud services, no internet required after setup.

## Hardware Expectations

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| RAM | 8 GB | 16 GB+ |
| Disk | 10 GB free | 20 GB free |
| CPU | 4 cores | 8+ cores |
| GPU | Not required | NVIDIA GPU speeds up responses significantly |

> **Note:** The llama3 model is ~4.7 GB. First-time setup will download ~6 GB total for both models.

## Setup & Installation

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/) installed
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

This starts four services:
- **Qdrant** (vector database) on port 6333
- **Ollama** (AI models) on port 11434
- **Arize Phoenix** (LLM observability) on port 6006
- **Streamlit app** (user interface) on port 8501

### Step 3: Pull the Required AI Models

The Ollama container needs to download the AI models on first run. Execute these commands:

```bash
# Pull the language model (~4.7 GB)
docker compose exec ollama ollama pull llama3

# Pull the embedding model (~274 MB)
docker compose exec ollama ollama pull nomic-embed-text
```

> **Tip:** This only needs to be done once. The models are stored in a Docker volume and persist across restarts.

### Step 4: Open the App

Open your browser and go to:

```
http://localhost:8501
```

## Usage

1. **Add Documents** — Use the file uploader to add your PDF files
2. **Select Scope** — Pick which documents the assistant should search through
3. **Ask Away** — Type your question in the chat box and get answers from your documents

## Stopping the App

```bash
docker compose down
```

To also remove stored data (uploaded documents and models):

```bash
docker compose down -v
```

## GPU Support (Optional)

If you have an NVIDIA GPU and want faster responses:

1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
2. Uncomment the GPU section in `docker-compose.yml` under the `ollama` service
3. Restart: `docker compose up -d`

## LLM Observability with Arize Phoenix

[Arize Phoenix](https://github.com/Arize-ai/phoenix) is an open-source observability tool that captures and visualizes every AI operation in the app — embeddings, retrieval queries, LLM calls, and full chain executions.

### What It Shows You

- **Traces:** End-to-end view of each user question, from document retrieval to final answer
- **Spans:** Individual operations (embedding generation, vector search, LLM inference) with latency and token counts
- **Debugging:** Inspect the exact prompts sent to the model and the retrieved document chunks

### How to Access

Once all services are running, open your browser to:

```
http://localhost:6006
```

The Phoenix dashboard starts automatically — no extra setup needed. Every question asked through the Document Assistant will appear as a trace in Phoenix.

### Architecture

```
User Question → Streamlit App → LangChain (instrumented with OpenTelemetry)
                                    ↓
                              Phoenix Collector (http://phoenix:6006/v1/traces)
                                    ↓
                              Phoenix Dashboard (http://localhost:6006)
```

The app uses `openinference-instrumentation-langchain` to automatically capture all LangChain operations and export them via OpenTelemetry to the Phoenix collector running in Docker.

## Developer Notes

- **Qdrant Dashboard:** Inspect stored vectors at `http://localhost:6333/dashboard`
- **Phoenix Dashboard:** View LLM traces at `http://localhost:6006`
- **Metadata Filtering:** Each PDF chunk stores `source_filename` in its metadata. When users select specific documents, a Qdrant `MatchAny` filter restricts search to only those files. See comments in `app.py` for details.
- **Architecture:** Streamlit app → LangChain → Ollama (embeddings + LLM) + Qdrant (vector search) → Phoenix (traces)

## Project Structure

```
├── app.py                 # Main Streamlit application (with Phoenix tracing)
├── requirements.txt       # Python dependencies (includes Phoenix + OpenInference)
├── Dockerfile             # Container for the Streamlit app
├── docker-compose.yml     # Orchestrates all services (app, Qdrant, Ollama, Phoenix)
├── tests/                 # Test PDFs and scripts
├── CLAUDE.md              # Project context for Claude Code
├── .claudeskills          # Skills definition
└── README.md              # This file
```
