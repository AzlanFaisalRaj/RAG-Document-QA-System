import os
import time
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==============================
# PAGE CONFIG (must be first st. call)
# ==============================
st.set_page_config(
    page_title="DocQ&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================
# ENV SETUP
# Works locally with a .env file and on Streamlit Community Cloud
# with secrets set in the app's Settings > Secrets panel.
# ==============================
load_dotenv()


def get_key(name: str) -> str | None:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name)


GROQ_API_KEY = get_key("GROQ_API_KEY")
GOOGLE_API_KEY = get_key("GOOGLE_API_KEY")

if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY


# ==============================
# THEME (light, indigo accent)
# ==============================
st.markdown(
    """
    <style>
    .stApp {
        background: #f7f8fc;
    }
    #MainMenu, footer, header {visibility: hidden;}

    .hero {
        padding: 2rem 2.2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #eef1ff 0%, #f7f8fc 100%);
        border: 1px solid #e3e6f7;
        margin-bottom: 1.6rem;
    }
    .hero h1 {
        font-size: 2rem;
        margin: 0 0 0.3rem 0;
        color: #1e2140;
    }
    .hero p {
        color: #5b5f7a;
        margin: 0;
        font-size: 1rem;
    }

    .card {
        background: #ffffff;
        border: 1px solid #e9ebf5;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 2px 10px rgba(30, 33, 64, 0.04);
        margin-bottom: 1.2rem;
    }

    .answer-box {
        background: #ffffff;
        border-left: 4px solid #4f5df0;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        font-size: 1.02rem;
        line-height: 1.55;
        color: #22243c;
    }

    .chunk-box {
        background: #fafbff;
        border: 1px solid #e9ebf5;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.6rem;
        font-size: 0.92rem;
        color: #40435e;
    }

    div.stButton > button {
        background: #4f5df0;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.3rem;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background: #3f4bd6;
        color: white;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e9ebf5;
    }

    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .status-ok { background: #e5f8ee; color: #12805c; }
    .status-warn { background: #fdeeee; color: #c23b3b; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================
# HERO
# ==============================
st.markdown(
    """
    <div class="hero">
        <h1>📄 Document Q&A</h1>
        <p>Ask questions about your PDFs, answered strictly from their content using Gemma on Groq.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================
# LLM SETUP (only once keys are present)
# ==============================
missing_keys = [n for n, v in [("GROQ_API_KEY", GROQ_API_KEY), ("GOOGLE_API_KEY", GOOGLE_API_KEY)] if not v]

llm = None
if not missing_keys:
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model="gemma2-9b-it",
        temperature=0.7,
    )


# ==============================
# PROMPT TEMPLATE
# ==============================
prompt = ChatPromptTemplate.from_template(
    """
Answer the question based only on the given context.

<context>
{context}
</context>

Question: {input}

If the answer is not in the context, just say:
"I don't know based on the provided documents."
"""
)


# ==============================
# VECTOR DB CREATION (built automatically, cached across reruns)
# ==============================
@st.cache_resource(show_spinner="Reading PDFs and building the index...")
def build_vector_store(pdf_folder: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    docs = PyPDFDirectoryLoader(pdf_folder).load()

    if not docs:
        raise ValueError("No PDFs found in the pdf_files folder.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_docs = splitter.split_documents(docs)
    return FAISS.from_documents(final_docs, embeddings)


vector_store = None
vector_error = None

if not missing_keys:
    try:
        vector_store = build_vector_store("./pdf_files")
    except Exception as e:
        vector_error = str(e)


# ==============================
# SIDEBAR
# ==============================
with st.sidebar:
    st.markdown("### Setup")

    if missing_keys:
        st.markdown(
            f'<span class="status-pill status-warn">Missing: {", ".join(missing_keys)}</span>',
            unsafe_allow_html=True,
        )
        st.caption("Add these in a local .env file, or in Settings > Secrets once deployed on Streamlit Community Cloud.")
    else:
        st.markdown('<span class="status-pill status-ok">API keys loaded</span>', unsafe_allow_html=True)

    st.write("")

    if vector_store is not None:
        st.markdown('<span class="status-pill status-ok">Vector store ready</span>', unsafe_allow_html=True)
    elif vector_error:
        st.markdown('<span class="status-pill status-warn">Vector store failed</span>', unsafe_allow_html=True)
        st.caption(vector_error)

    if st.button("Rebuild Vector Store", use_container_width=True, disabled=bool(missing_keys)):
        build_vector_store.clear()
        st.rerun()


# ==============================
# MAIN Q&A
# ==============================
st.markdown('<div class="card">', unsafe_allow_html=True)
user_question = st.text_input("Ask a question from your documents", placeholder="e.g. What is the termination clause?")
st.markdown("</div>", unsafe_allow_html=True)

if user_question:
    if missing_keys:
        st.warning("Add your API keys first, from the sidebar.")
        st.stop()

    if vector_store is None:
        st.warning("The vector store is not ready. Check the sidebar for the error and try Rebuild.")
        st.stop()

    retriever = vector_store.as_retriever()
    start = time.process_time()

    docs = retriever.invoke(user_question)
    context = "\n\n".join(doc.page_content for doc in docs)

    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "input": user_question})

    end = time.process_time()

    st.markdown("#### Answer")
    st.markdown(f'<div class="answer-box">{response}</div>', unsafe_allow_html=True)
    st.caption(f"Response time: {end - start:.2f} seconds")

    with st.expander("Document similarity search"):
        for i, doc in enumerate(docs):
            st.markdown(f'<div class="chunk-box"><b>Chunk {i + 1}</b><br>{doc.page_content}</div>', unsafe_allow_html=True)