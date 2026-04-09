import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Tunable parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
NUM_RETRIEVED_DOCS = 4
GROQ_MODEL = "llama-3.1-8b-instant"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

st.set_page_config(
    page_title="Document QA",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Document QA with LangChain")
st.markdown("Upload a document and ask questions about its content.")


def get_api_key() -> str:
    """Return the Groq API key from sidebar input or environment variable."""
    key = st.session_state.get("groq_api_key") or os.getenv("GROQ_API_KEY", "")
    return key


def load_document(uploaded_file) -> list:
    """Load a document from an uploaded file and return a list of LangChain Documents."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
        docs = loader.load()
    finally:
        os.unlink(tmp_path)

    return docs


def build_vectorstore(docs: list) -> FAISS:
    """Split documents and build a FAISS vector store using local HuggingFace embeddings."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def build_chain(vectorstore: FAISS, api_key: str) -> ConversationalRetrievalChain:
    """Build a conversational retrieval chain backed by the vector store."""
    llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    st.session_state["memory"] = memory
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": NUM_RETRIEVED_DOCS}),
        memory=memory,
    )
    return chain


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Your Groq API key (free at console.groq.com). Alternatively set GROQ_API_KEY in a .env file.",
    )
    if api_key_input:
        st.session_state["groq_api_key"] = api_key_input

    st.divider()
    st.header("📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"],
        help="Upload a PDF or plain-text file to ask questions about.",
    )

    if uploaded_file:
        api_key = get_api_key()
        if not api_key:
            st.warning("Please enter your Groq API key above.")
        else:
            with st.spinner("Processing document…"):
                try:
                    docs = load_document(uploaded_file)
                    vectorstore = build_vectorstore(docs)
                    st.session_state["chain"] = build_chain(vectorstore, api_key)
                    st.session_state["chat_history"] = []
                    st.session_state["processed_file"] = uploaded_file.name
                    st.success(f"✅ Ready! Loaded **{len(docs)}** page(s).")
                except Exception as exc:
                    st.error(f"Error processing document: {exc}")

    if st.session_state.get("processed_file"):
        st.info(f"Active document: **{st.session_state['processed_file']}**")

    if st.button("🗑️ Clear conversation"):
        st.session_state["chat_history"] = []
        if "memory" in st.session_state:
            st.session_state["memory"].clear()
        st.session_state.pop("chain", None)
        st.session_state.pop("memory", None)
        st.session_state.pop("processed_file", None)
        st.rerun()

# --- Chat area ---
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your document…"):
    if "chain" not in st.session_state:
        st.warning("Please upload a document first.")
    else:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = st.session_state["chain"].invoke({"question": prompt})
                    answer = result["answer"]
                except Exception as exc:
                    answer = f"⚠️ Error: {exc}"
            st.markdown(answer)

        st.session_state["chat_history"].append({"role": "assistant", "content": answer})
