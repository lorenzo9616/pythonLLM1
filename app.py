"""
Local PDF Question-Answering Application
=========================================
A friendly document assistant that lets users drop PDFs into a folder
or upload them directly, choose which documents to reference, and ask
questions in plain English.

LangChain stack (modern, LCEL-based):
  - ChatOllama                     — chat-native LLM (vs old completion API)
  - OllamaEmbeddings               — local embeddings via langchain-ollama
  - SemanticChunker                — meaning-aware splitting (vs fixed-size)
  - MultiQueryRetriever            — multi-phrasing retrieval for better recall
  - create_history_aware_retriever — question reformulation using chat history
  - create_retrieval_chain (LCEL)  — replaces legacy ConversationalRetrievalChain
  - RunnableWithMessageHistory     — clean session memory (vs manual list sync)
"""

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchAny
import tempfile
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
COLLECTION_NAME = "pdf_documents"
EMBEDDING_DIM = 768  # nomic-embed-text output dimension
PDF_FOLDER = "/app/pdf"  # Drop PDFs here — loaded automatically on startup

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
    html, body, [class*="css"] {
        font-size: 20px !important;
        color: #1a1a1a !important;
        background-color: #fafafa !important;
    }
    h1 { font-size: 2.2rem !important; color: #003366 !important; }
    h2 { font-size: 1.8rem !important; color: #003366 !important; }
    h3 { font-size: 1.5rem !important; color: #004080 !important; }
    .stButton > button {
        font-size: 1.2rem !important;
        padding: 0.8rem 1.6rem !important;
        border-radius: 8px !important;
        background-color: #005599 !important;
        color: #ffffff !important;
        border: none !important;
    }
    .stButton > button:hover { background-color: #003d73 !important; }
    .stChatMessage { font-size: 1.1rem !important; }
    section[data-testid="stSidebar"] { background-color: #f0f4f8 !important; }
    .stFileUploader label { font-size: 1.1rem !important; }
    .stMultiSelect label { font-size: 1.1rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached clients & models
# ---------------------------------------------------------------------------

@st.cache_resource
def get_qdrant_client():
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


@st.cache_resource
def get_embeddings():
    # langchain-ollama package — preferred over langchain_community
    return OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)


@st.cache_resource
def get_llm():
    # ChatOllama uses the chat interface (system prompts, message roles)
    # vs old Ollama which used the plain completion interface
    return ChatOllama(model="llama3", base_url=OLLAMA_BASE_URL, temperature=0)


def ensure_collection_exists(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


# ---------------------------------------------------------------------------
# Helper: list unique PDF filenames stored in Qdrant
# ---------------------------------------------------------------------------
def get_stored_filenames(client: QdrantClient) -> list[str]:
    filenames = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            name = point.payload.get("metadata", {}).get("source_filename")
            if name:
                filenames.add(name)
        if offset is None:
            break
    return sorted(filenames)


# ---------------------------------------------------------------------------
# Helper: ingest a PDF from a file path
# ---------------------------------------------------------------------------
def ingest_pdf_from_path(pdf_path: str, filename: str, client: QdrantClient, embeddings) -> int:
    """
    Split and store a PDF using SemanticChunker.

    SemanticChunker embeds each sentence and detects meaning shifts to find
    split boundaries — producing coherent chunks instead of arbitrary fixed-size
    cuts. Better chunks → better retrieval accuracy.
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Semantic splitting: finds breakpoints where topic/meaning changes
    splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    chunks = splitter.split_documents(pages)

    # Attach filename as metadata for per-document filtering in Qdrant
    for chunk in chunks:
        chunk.metadata["source_filename"] = filename

    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        url=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
        force_recreate=False,
    )

    return len(chunks)


# ---------------------------------------------------------------------------
# Helper: ingest a PDF from an uploaded file object
# ---------------------------------------------------------------------------
def ingest_pdf(uploaded_file, client: QdrantClient, embeddings) -> int:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        return ingest_pdf_from_path(tmp_path, uploaded_file.name, client, embeddings)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Build the LCEL retrieval chain for selected documents
# ---------------------------------------------------------------------------
def build_chain(selected_files: list[str], embeddings, llm):
    """
    Constructs the full LCEL RAG chain:

    1. MultiQueryRetriever      — generates 3 query phrasings to improve recall
    2. history_aware_retriever  — reformulates the question using chat history
    3. create_retrieval_chain   — orchestrates retrieval + answer generation
    4. RunnableWithMessageHistory — binds session memory to the chain

    Replaces the legacy ConversationalRetrievalChain + ConversationBufferMemory.
    """

    # Qdrant filter: only search chunks belonging to selected documents
    qdrant_filter = Filter(
        must=[FieldCondition(
            key="metadata.source_filename",
            match=MatchAny(any=selected_files),
        )]
    )

    vector_store = QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    base_retriever = vector_store.as_retriever(
        search_kwargs={"k": 4, "filter": qdrant_filter}
    )

    # MultiQueryRetriever: LLM generates alternative phrasings of the question,
    # retrieves for each, then deduplicates — improves recall for domain-specific docs
    multi_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
        include_original=True,
    )

    # Prompt to reformulate the question as standalone given prior chat history
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Given the chat history and the user's latest question, rewrite the question "
         "as a self-contained standalone question. Do NOT answer it — only reformulate "
         "it if needed, otherwise return it unchanged."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # history_aware_retriever reformulates the question before retrieval
    history_aware_retriever = create_history_aware_retriever(
        llm, multi_retriever, contextualize_prompt
    )

    # QA prompt: answer grounded in retrieved context
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful document assistant. Answer the question using only "
         "the information found in the documents below. If the answer is not in "
         "the documents, say so clearly. Keep answers clear and easy to understand.\n\n"
         "Documents:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    # RunnableWithMessageHistory: manages chat history automatically —
    # no manual add_user_message / add_ai_message calls needed
    return RunnableWithMessageHistory(
        rag_chain,
        lambda session_id: st.session_state.lc_chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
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

    # Session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_chat_history" not in st.session_state:
        # Single InMemoryChatMessageHistory per browser session —
        # RunnableWithMessageHistory reads and writes this automatically
        st.session_state.lc_chat_history = InMemoryChatMessageHistory()

    # Connect to services
    try:
        client = get_qdrant_client()
        embeddings = get_embeddings()
        llm = get_llm()
        ensure_collection_exists(client)
    except Exception as e:
        st.error(
            "Having trouble connecting to the background services. "
            "Please make sure all services are running. "
            f"Details: {e}"
        )
        return

    # ==================================================================
    # Auto-load PDFs dropped into /app/pdf
    # ==================================================================
    stored_filenames_set = set(get_stored_filenames(client))
    folder_pdfs = []
    if os.path.isdir(PDF_FOLDER):
        folder_pdfs = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]
    new_pdfs = [f for f in folder_pdfs if f not in stored_filenames_set]

    if new_pdfs:
        st.info(f"Found {len(new_pdfs)} new document(s) in your pdf folder. Loading them now...")
        for filename in new_pdfs:
            with st.spinner(f"Reading '{filename}'... please wait."):
                try:
                    n = ingest_pdf_from_path(os.path.join(PDF_FOLDER, filename), filename, client, embeddings)
                    st.success(f"'{filename}' added to your library! ({n} sections stored)")
                except Exception as e:
                    st.error(f"Problem reading '{filename}'. Details: {e}")

    # ==================================================================
    # STEP 1: Add Your Documents
    # ==================================================================
    st.markdown("---")
    st.header("Step 1: Add Your Documents")
    st.markdown(
        "**Easiest way:** Copy any PDF into the **pdf** folder next to this app "
        "— it loads automatically when you refresh.  \n"
        "You can also upload a file directly below."
    )

    uploaded_files = st.file_uploader(
        "Or choose a PDF file to upload",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple files at once. Only PDF files are supported.",
    )

    if uploaded_files:
        if st.button("Add these documents to my library", use_container_width=True):
            for uploaded_file in uploaded_files:
                with st.spinner(f"Reading '{uploaded_file.name}'... please wait."):
                    try:
                        n = ingest_pdf(uploaded_file, client, embeddings)
                        st.success(
                            f"'{uploaded_file.name}' has been added to your library! "
                            f"({n} sections stored)"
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
        "Select which documents the assistant should look through "
        "when answering your questions."
    )

    stored_files = get_stored_filenames(client)

    if not stored_files:
        st.info("Your library is empty. Please add some documents in Step 1 above.")
        selected_files = []
    else:
        selected_files = st.multiselect(
            "Which documents should I look at?",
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
        st.info("Please add and select at least one document above before asking a question.")
    else:
        st.markdown(f"I will look through **{len(selected_files)}** document(s) to find your answer.")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Type your question here..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Looking through your documents for an answer..."):
                    try:
                        chain = build_chain(selected_files, embeddings, llm)
                        result = chain.invoke(
                            {"input": prompt},
                            config={"configurable": {"session_id": "default"}},
                        )
                        answer = result["answer"]
                        st.markdown(answer)

                        # Show which documents were referenced
                        source_files = {
                            doc.metadata.get("source_filename", "Unknown")
                            for doc in result.get("context", [])
                        }
                        if source_files:
                            st.caption("Answer found in: " + ", ".join(f"*{f}*" for f in source_files))

                        st.session_state.messages.append({"role": "assistant", "content": answer})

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
