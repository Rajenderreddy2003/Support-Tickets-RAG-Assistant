import os
from pathlib import Path

import streamlit as st

# Use community loader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document as LC_Document

# ---------------- CONFIG ----------------
PDF_PATH = "support_tickets.pdf"
PERSIST_DIR = "chroma_persist"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 70
# retrieval
RETRIEVAL_K = 6
# LLM
LLM_MODEL = "gemini-2.5-flash"

# API key if needed
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

st.set_page_config(page_title="Support Tickets RAG", layout="wide")
st.title("Support Tickets RAG")

if not Path(PDF_PATH).exists():
    st.error(f"PDF not found at: {PDF_PATH}")
    st.stop()

# ---------------- Helpers ----------------
def load_pdf_pages(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return pages

# ---------------- Cached: load docs (pages) ----------------
@st.cache_data(show_spinner=False)
def get_pages(pdf_path: str):
    return load_pdf_pages(pdf_path)

# ---------------- Cached resource: embeddings + vectorstore ----------------
@st.cache_resource(show_spinner=False)
def get_vectorstore(pages):
    # 1) split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = splitter.split_documents(pages)

    if len(docs) == 0:
        raise ValueError("No chunks produced. Check PDF or chunk settings.")

    st.info(f"Preparing embeddings for {len(docs)} chunks (this runs once).")

    # 2) embeddings (CPU by default).
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL, model_kwargs={"device": "cpu"})

    # 3) If PERSIST_DIR exists, try to load prebuilt Chroma; else create and persist
    persist_dir = Path(PERSIST_DIR)
    if persist_dir.exists() and any(persist_dir.iterdir()):
        # Load existing Chroma
        vs = Chroma(persist_directory=str(persist_dir), embedding_function=embeddings)
        retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": RETRIEVAL_K,"fetch_k": 20})
        return vs, retriever

    # 4) Build new Chroma and persist
    vs = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=str(persist_dir))
    # ensure persistence
    try:
        vs.persist()
    except Exception:
        # some wrappers persist automatically; ignore if method not found
        pass

    retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": RETRIEVAL_K,"fetch_k": 20})
    return vs, retriever

# ---------------- Build / Load ----------------
with st.spinner("Loading PDF pages..."):
    pages = get_pages(PDF_PATH)

with st.spinner("Loading/creating vectorstore..."):
    vectorstore, retriever = get_vectorstore(pages)

st.success("Vectorstore ready.")

# ---------------- LLM ----------------
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.2)

SYSTEM_PROMPT = """
You are a Support Ticket QA Assistant.
Use ONLY the context from the retrieved documents.
Provide a detailed and helpful answer with explanations, steps, bullet points when relevant.
If the answer is not in the context, say: "The document does not contain that information."
"""

def rag_answer(query: str):
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant excerpts found."
    context = "\n\n".join([d.page_content for d in docs])
    prompt = f"""
    You are answering a question using the ticket context below.

    --- TICKET CONTEXT ---
    {context}
    ----------------------

    Question:
    {query}

    Write a detailed, multi-sentence answer using only the context.
    """
    response = llm.invoke([("system", SYSTEM_PROMPT), ("human", prompt)])
    return getattr(response, "content", str(response))

# ---------------- UI ----------------
q = st.text_input("Ask a question about tickets:")

if st.button("Get Answer"):
    if not q.strip():
        st.warning("Enter a question.")
    else:
        with st.spinner("Retrieving answer..."):
            ans = rag_answer(q.strip())
        st.subheader("Answer")
        st.write(ans)
