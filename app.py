"""
Local PDF Question-Answering Application
=========================================
A friendly document assistant that lets users upload PDFs,
select which documents to reference, and ask questions in plain English.

Uses LangChain for orchestration, Qdrant for document storage,
and Ollama for local AI processing — all running on your machine.
"""

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_qdrant import QdrantVectorStore
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchAny
import tempfile
import os

# ---------------------------------------------------------------------------
# LLM Observability — Arize Phoenix via OpenTelemetry
# ---------------------------------------------------------------------------
# Sends traces for every LangChain operation (retrieval, LLM calls, chains)
# to a Phoenix collector running in Docker. View the dashboard at the
# PHOENIX_COLLECTOR_ENDPOINT (default http://localhost:6006).
# ---------------------------------------------------------------------------
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace as trace_api
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

PHOENIX_COLLECTOR_ENDPOINT = os.getenv(
    "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"
)
_phoenix_resource = Resource(attributes={"project.name": "document-assistant"})
_tracer_provider = trace_sdk.TracerProvider(resource=_phoenix_resource)
_tracer_provider.add_span_processor(
    SimpleSpanProcessor(
        OTLPSpanExporter(endpoint=f"{PHOENIX_COLLECTOR_ENDPOINT}/v1/traces")
    )
)
trace_api.set_tracer_provider(_tracer_provider)
LangChainInstrumentor().instrument(tracer_provider=_tracer_provider)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
COLLECTION_NAME = "pdf_documents"
EMBEDDING_DIM = 768  # nomic-embed-text output dimension

# ---------------------------------------------------------------------------
# Page config & custom CSS for accessibility (large fonts, high contrast)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Your Document Assistant",
    page_icon="📖",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Base font size for readability */
    html, body, [class*="css"] {
        font-size: 20px !important;
        color: #1a1a1a !important;
        background-color: #fafafa !important;
    }
    /* Headings */
    h1 { font-size: 2.2rem !important; color: #003366 !important; }
    h2 { font-size: 1.8rem !important; color: #003366 !important; }
    h3 { font-size: 1.5rem !important; color: #004080 !important; }
    /* Buttons — large and high contrast */
    .stButton > button {
        font-size: 1.2rem !important;
        padding: 0.8rem 1.6rem !important;
        border-radius: 8px !important;
        background-color: #005599 !important;
        color: #ffffff !important;
        border: none !important;
    }
    .stButton > button:hover {
        background-color: #003d73 !important;
    }
    /* Chat messages */
    .stChatMessage { font-size: 1.1rem !important; }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f0f4f8 !important;
    }
    /* File uploader text */
    .stFileUploader label { font-size: 1.1rem !important; }
    /* Multiselect */
    .stMultiSelect label { font-size: 1.1rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Initialize clients (cached so they persist across reruns)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_qdrant_client():
    """Connect to the Qdrant vector database."""
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


@st.cache_resource
def get_embeddings():
    """Load the local embedding model via Ollama."""
    return OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)


@st.cache_resource
def get_llm():
    """Load the local language model via Ollama."""
    return Ollama(model="llama3", base_url=OLLAMA_BASE_URL)


def ensure_collection_exists(client: QdrantClient):
    """Create the document collection in Qdrant if it doesn't exist yet."""
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


# ---------------------------------------------------------------------------
# Helper: list all unique PDF filenames stored in Qdrant
# ---------------------------------------------------------------------------
def get_stored_filenames(client: QdrantClient) -> list[str]:
    """Scroll through stored points and collect unique source filenames."""
    filenames = set()
    offset = None
    while True:
        results = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, offset = results
        for point in points:
            meta = point.payload.get("metadata", {})
            name = meta.get("source_filename")
            if name:
                filenames.add(name)
        if offset is None:
            break
    return sorted(filenames)


# ---------------------------------------------------------------------------
# Helper: process and store a PDF
# ---------------------------------------------------------------------------
def ingest_pdf(uploaded_file, client: QdrantClient, embeddings):
    """
    Parse a PDF, split it into manageable pieces, and store them
    with the filename attached as metadata so we can filter later.
    """
    # Write uploaded file to a temp location so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(pages)

        # ------------------------------------------------------------------
        # METADATA FILTERING LOGIC:
        # We attach "source_filename" to every chunk's metadata. Later, when
        # the user selects specific documents, we build a Qdrant filter that
        # matches only chunks whose "source_filename" is in the selected list.
        # This ensures the AI only reads from the documents the user chose.
        # ------------------------------------------------------------------
        for chunk in chunks:
            chunk.metadata["source_filename"] = uploaded_file.name

        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            url=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
            force_recreate=False,
        )

        return len(chunks)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Helper: build a retriever that only searches selected documents
# ---------------------------------------------------------------------------
def get_filtered_retriever(selected_files: list[str], embeddings):
    """
    Build a retriever that uses Qdrant metadata filtering.

    METADATA FILTERING LOGIC:
    We create a Qdrant Filter with a FieldCondition using MatchAny.
    This tells Qdrant: "Only return chunks where the 'source_filename'
    field matches one of the filenames the user selected."
    This way, if the user uploaded 5 documents but only selected 2,
    the AI will only look at those 2 documents when answering.
    """
    qdrant_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.source_filename",
                match=MatchAny(any=selected_files),
            )
        ]
    )

    vector_store = QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    return vector_store.as_retriever(
        search_kwargs={"k": 4, "filter": qdrant_filter}
    )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main():
    st.title("📖 Your Document Assistant")
    st.markdown(
        "Welcome! This tool helps you **find answers inside your own documents**. "
        "Simply add your files, choose which ones to look at, and ask a question."
    )

    # Initialize session state for chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Connect to services
    try:
        client = get_qdrant_client()
        embeddings = get_embeddings()
        llm = get_llm()
        ensure_collection_exists(client)
    except Exception as e:
        st.error(
            "Having trouble connecting to the background services. "
            "Please make sure all services are running (see the setup guide). "
            f"Details: {e}"
        )
        return

    # ==================================================================
    # STEP 1: Add Your Documents
    # ==================================================================
    st.markdown("---")
    st.header("Step 1: Add Your Documents")
    st.markdown(
        "Upload one or more PDF files below. They will be added to your "
        "personal digital library so you can search through them later."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files to add",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple files at once. Only PDF files are supported.",
    )

    if uploaded_files:
        if st.button("Add these documents to my library", use_container_width=True):
            for uploaded_file in uploaded_files:
                with st.spinner(f"Reading '{uploaded_file.name}'... please wait."):
                    try:
                        num_chunks = ingest_pdf(uploaded_file, client, embeddings)
                        st.success(
                            f"'{uploaded_file.name}' has been added to your library successfully! "
                            f"({num_chunks} sections stored)"
                        )
                    except Exception as e:
                        st.error(
                            f"Sorry, there was a problem reading '{uploaded_file.name}'. "
                            f"Please make sure it's a valid PDF file. Details: {e}"
                        )

    # ==================================================================
    # STEP 2: Choose Which Documents to Read
    # ==================================================================
    st.markdown("---")
    st.header("Step 2: Choose Which Documents to Read")
    st.markdown(
        "Select which documents from your library the assistant should look "
        "through when answering your questions."
    )

    stored_files = get_stored_filenames(client)

    if not stored_files:
        st.info(
            "Your library is empty. Please add some documents in Step 1 above."
        )
        selected_files = []
    else:
        selected_files = st.multiselect(
            "Which documents should I look at to answer your question?",
            options=stored_files,
            default=stored_files,
            help="Pick one or more documents. The assistant will only search within these.",
        )

    # ==================================================================
    # STEP 3: Ask Your Question
    # ==================================================================
    st.markdown("---")
    st.header("Step 3: Ask Your Question")

    if not selected_files:
        st.info(
            "Please add and select at least one document above before asking a question."
        )
    else:
        st.markdown(
            f"I will look through **{len(selected_files)}** document(s) to find your answer."
        )

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input(
            "Type your question here...",
        ):
            # Show user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Looking through your documents for an answer..."):
                    try:
                        retriever = get_filtered_retriever(selected_files, embeddings)
                        memory = ConversationBufferMemory(
                            memory_key="chat_history",
                            return_messages=True,
                            output_key="answer",
                        )
                        # Load previous conversation turns into memory
                        for i in range(0, len(st.session_state.chat_history), 2):
                            if i + 1 < len(st.session_state.chat_history):
                                memory.chat_memory.add_user_message(
                                    st.session_state.chat_history[i]
                                )
                                memory.chat_memory.add_ai_message(
                                    st.session_state.chat_history[i + 1]
                                )

                        chain = ConversationalRetrievalChain.from_llm(
                            llm=llm,
                            retriever=retriever,
                            memory=memory,
                            return_source_documents=True,
                        )

                        result = chain.invoke({"question": prompt})
                        answer = result["answer"]

                        st.markdown(answer)

                        # Show which documents were used (in friendly language)
                        source_files = set()
                        for doc in result.get("source_documents", []):
                            name = doc.metadata.get("source_filename", "Unknown")
                            source_files.add(name)
                        if source_files:
                            sources_text = ", ".join(f"*{f}*" for f in source_files)
                            st.caption(f"Answer found in: {sources_text}")

                        # Update history
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )
                        st.session_state.chat_history.extend([prompt, answer])

                    except Exception as e:
                        st.error(
                            "Sorry, I had trouble finding an answer. Please try again. "
                            f"Details: {e}"
                        )

    # ==================================================================
    # Sidebar: Library Overview
    # ==================================================================
    with st.sidebar:
        st.header("📚 Your Library")
        if stored_files:
            st.markdown(f"You have **{len(stored_files)}** document(s):")
            for f in stored_files:
                st.markdown(f"• {f}")
        else:
            st.markdown("No documents added yet.")

        st.markdown("---")
        st.markdown(
            "*This assistant works entirely on your computer. "
            "Your documents are never sent to the internet.*"
        )


if __name__ == "__main__":
    main()
