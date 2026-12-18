import json
import os
import tempfile
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --- Paths & Page Configuration ---
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
FAISS_INDEX_DIR = BASE_DIR / "faiss_local_index"
MANIFEST_PATH = FAISS_INDEX_DIR / "manifest.json"

load_dotenv(ENV_PATH)

st.set_page_config(page_title="Multi-PDF RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Multi-PDF RAG Assistant")
st.caption(
    "Upload multiple PDFs, index them with HuggingFace embeddings + FAISS, "
    "and ask questions with exact file & page citations."
)


# --- Verify API Key ---
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "Missing `OPENAI_API_KEY`. Add it to `.env` next to `rag_app.py` or set it "
        "in your environment before running Streamlit."
    )
    st.stop()


@st.cache_resource
def load_embeddings():
    """Cache the local HuggingFace embedding model so it loads only once."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_manifest() -> list[str]:
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
        except Exception:
            pass
    return []


def save_manifest(filenames: list[str]) -> None:
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(filenames, indent=2), encoding="utf-8")


# --- Session State Initialization (with Auto-Load from Local FAISS) ---
if "vector_store" not in st.session_state:
    index_file = FAISS_INDEX_DIR / "index.faiss"
    if index_file.exists():
        embeddings = load_embeddings()
        store = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        st.session_state.vector_store = store
        st.session_state.chunk_count = store.index.ntotal
        st.session_state.indexed_files = load_manifest()
    else:
        st.session_state.vector_store = None
        st.session_state.chunk_count = 0
        st.session_state.indexed_files = []

if "messages" not in st.session_state:
    st.session_state.messages = []


def build_vector_store(uploaded_files):
    """Load multiple PDFs, preserve filenames & 1-indexed pages, chunk, and build FAISS."""
    all_documents = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = uploaded_file.name
                doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
            all_documents.extend(docs)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(all_documents)

    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    filenames = [f.name for f in uploaded_files]
    vector_store.save_local(str(FAISS_INDEX_DIR))
    save_manifest(filenames)

    return vector_store, len(chunks), filenames


def format_docs(docs):
    """Format retrieved chunks with file and page metadata for the LLM prompt."""
    formatted_parts = []
    for doc in docs:
        source_file = doc.metadata.get("source_file", "Unknown file")
        page_num = doc.metadata.get("page_number", "?")
        formatted_parts.append(
            f"[File: {source_file}, Page: {page_num}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_parts)


def answer_question(question: str, vector_store: FAISS):
    """Retrieve chunks across all indexed PDFs and return an answer with citations."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(question)

    context = format_docs(retrieved_docs)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful research assistant. Answer the user's question using ONLY "
            "the provided context from the uploaded PDF documents. If the answer is not in "
            "the context, say so clearly. Keep your answer concise and accurate.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    seen = set()
    sources = []
    for doc in retrieved_docs:
        src = (
            doc.metadata.get("source_file", "Unknown file"),
            doc.metadata.get("page_number", "?"),
        )
        if src not in seen:
            seen.add(src)
            sources.append({"file": src[0], "page": src[1]})

    return answer, sources


# --- Sidebar: Multi-PDF Upload & Index Controls ---
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Select multiple PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Build Vector Database", type="primary", disabled=not uploaded_files):
        with st.spinner("Chunking, embedding with HuggingFace, and saving FAISS index..."):
            vector_store, chunk_count, filenames = build_vector_store(uploaded_files)
            st.session_state.vector_store = vector_store
            st.session_state.chunk_count = chunk_count
            st.session_state.indexed_files = filenames
            st.session_state.messages = []
        st.success(
            f"Indexed **{chunk_count}** chunks across **{len(filenames)}** file(s) "
            f"and saved to `{FAISS_INDEX_DIR.name}/`."
        )

    if st.session_state.vector_store is not None:
        st.divider()
        st.subheader("Index Status")
        st.metric("Total Chunks Indexed", st.session_state.chunk_count)
        if st.session_state.indexed_files:
            st.markdown("**Indexed Files:**")
            for name in st.session_state.indexed_files:
                st.markdown(f"- `{name}`")


# --- Main Chat Interface ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['file']}** — Page {s['page']}")

if st.session_state.vector_store is None:
    st.info(
        "Upload one or more PDF files in the sidebar and click "
        "**Build Vector Database** to start."
    )
else:
    if prompt_text := st.chat_input("Ask a question across all uploaded PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        with st.chat_message("user"):
            st.markdown(prompt_text)

        with st.chat_message("assistant"):
            with st.spinner("Searching across all indexed PDFs..."):
                answer, sources = answer_question(prompt_text, st.session_state.vector_store)
            st.markdown(answer)
            if sources:
                with st.expander("Sources", expanded=True):
                    for s in sources:
                        st.markdown(f"- **{s['file']}** — Page {s['page']}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })