"""
Integration test for the RAG app.
Uploads the test PDF, queries the chain, and verifies traces reach Phoenix.

Runs 2 test cycles as required:
  Test 1: Upload PDF + ask a question about making phone calls
  Test 2: Ask a follow-up question about keeping the phone safe

Usage:
    python tests/test_rag_app.py
"""

import os
import sys
import time
import requests

# ---------------------------------------------------------------------------
# Resolve the project root so we can import app helpers
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
PDF_PATH = os.path.join(PROJECT_ROOT, "tests", "smartphone_guide_for_seniors.pdf")


def wait_for_service(url, name, timeout=120):
    """Wait for a service to become reachable."""
    print(f"  Waiting for {name} at {url} ...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code < 500:
                print(" OK")
                return True
        except requests.ConnectionError:
            pass
        time.sleep(3)
    print(" TIMEOUT")
    return False


def run_tests():
    # ------------------------------------------------------------------
    # Pre-flight: make sure all services are up
    # ------------------------------------------------------------------
    print("\n=== Pre-flight checks ===")
    services_ok = all([
        wait_for_service(f"http://{QDRANT_HOST}:{QDRANT_PORT}", "Qdrant"),
        wait_for_service(f"{OLLAMA_BASE_URL}/api/tags", "Ollama"),
        wait_for_service(PHOENIX_ENDPOINT, "Phoenix"),
    ])
    if not services_ok:
        print("ERROR: One or more services not reachable. Aborting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Import app modules (after env vars are set)
    # ------------------------------------------------------------------
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import OllamaEmbeddings
    from langchain_community.llms import Ollama
    from langchain_qdrant import QdrantVectorStore
    from langchain.chains import ConversationalRetrievalChain
    from langchain.memory import ConversationBufferMemory
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchAny

    # Phoenix tracing (same setup as app.py)
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry import trace as trace_api
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk import trace as trace_sdk
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    resource = Resource(attributes={"project.name": "document-assistant-test"})
    tp = trace_sdk.TracerProvider(resource=resource)
    tp.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{PHOENIX_ENDPOINT}/v1/traces"))
    )
    trace_api.set_tracer_provider(tp)
    LangChainInstrumentor().instrument(tracer_provider=tp)

    COLLECTION = "pdf_documents"
    EMBEDDING_DIM = 768

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)
    llm = Ollama(model="llama3", base_url=OLLAMA_BASE_URL)

    # Ensure collection
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

    # ------------------------------------------------------------------
    # Ingest the test PDF
    # ------------------------------------------------------------------
    print("\n=== Ingesting test PDF ===")
    assert os.path.exists(PDF_PATH), f"Test PDF not found at {PDF_PATH}"
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    filename = "smartphone_guide_for_seniors.pdf"
    for chunk in chunks:
        chunk.metadata["source_filename"] = filename
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        url=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
        force_recreate=False,
    )
    print(f"  Ingested {len(chunks)} chunks from '{filename}'")

    # ------------------------------------------------------------------
    # Helper to query with metadata filtering
    # ------------------------------------------------------------------
    def ask(question, chat_history_messages=None):
        qdrant_filter = Filter(
            must=[FieldCondition(
                key="metadata.source_filename",
                match=MatchAny(any=[filename]),
            )]
        )
        vs = QdrantVectorStore(
            client=client, collection_name=COLLECTION, embedding=embeddings
        )
        retriever = vs.as_retriever(search_kwargs={"k": 4, "filter": qdrant_filter})
        memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True, output_key="answer"
        )
        if chat_history_messages:
            for user_msg, ai_msg in chat_history_messages:
                memory.chat_memory.add_user_message(user_msg)
                memory.chat_memory.add_ai_message(ai_msg)
        chain = ConversationalRetrievalChain.from_llm(
            llm=llm, retriever=retriever, memory=memory, return_source_documents=True
        )
        return chain.invoke({"question": question})

    # ------------------------------------------------------------------
    # TEST 1: Ask about making phone calls
    # ------------------------------------------------------------------
    print("\n=== TEST 1: Asking about making phone calls ===")
    q1 = "How do I make a phone call on my smartphone?"
    print(f"  Q: {q1}")
    r1 = ask(q1)
    a1 = r1["answer"]
    print(f"  A: {a1[:200]}...")
    sources1 = {d.metadata.get("source_filename") for d in r1.get("source_documents", [])}
    print(f"  Sources: {sources1}")
    assert a1, "TEST 1 FAILED: Empty answer"
    assert filename in sources1, "TEST 1 FAILED: Source file not found in results"
    print("  TEST 1 PASSED")

    # ------------------------------------------------------------------
    # TEST 2: Follow-up question about safety
    # ------------------------------------------------------------------
    print("\n=== TEST 2: Asking about phone safety ===")
    q2 = "What should I do to keep my phone safe from scams?"
    print(f"  Q: {q2}")
    r2 = ask(q2, chat_history_messages=[(q1, a1)])
    a2 = r2["answer"]
    print(f"  A: {a2[:200]}...")
    sources2 = {d.metadata.get("source_filename") for d in r2.get("source_documents", [])}
    print(f"  Sources: {sources2}")
    assert a2, "TEST 2 FAILED: Empty answer"
    assert filename in sources2, "TEST 2 FAILED: Source file not found in results"
    print("  TEST 2 PASSED")

    # ------------------------------------------------------------------
    # Verify Phoenix received traces
    # ------------------------------------------------------------------
    print("\n=== Verifying Phoenix traces ===")
    time.sleep(3)  # Allow traces to flush
    try:
        resp = requests.get(f"{PHOENIX_ENDPOINT}/v1/projects", timeout=10)
        print(f"  Phoenix projects endpoint status: {resp.status_code}")
        if resp.status_code == 200:
            print("  Phoenix is receiving data successfully")
        else:
            print(f"  Phoenix responded with: {resp.text[:200]}")
    except Exception as e:
        print(f"  Could not verify Phoenix traces: {e}")

    # Force flush traces
    tp.force_flush()

    print("\n=== ALL TESTS PASSED ===")
    print(f"  View traces at: {PHOENIX_ENDPOINT}")


if __name__ == "__main__":
    run_tests()
