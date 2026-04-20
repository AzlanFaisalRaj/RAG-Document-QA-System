import os
import time
import streamlit as st

from dotenv import load_dotenv

# LLM
from langchain_groq import ChatGroq

# Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Document Loader
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Vector Store
from langchain_community.vectorstores import FAISS

# Prompt + LCEL
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==============================
# ENV SETUP
# ==============================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
os.environ['GOOGLE_API_KEY'] = os.getenv("GOOGLE_API_KEY")


# ==============================
# STREAMLIT UI
# ==============================
st.title("Gemma Document Q&A System")


# ==============================
# LLM SETUP
# ==============================
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="gemma-7b-it",
    temperature=0.7
)


# ==============================
# PROMPT TEMPLATE
# ==============================
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the given context.

<context>
{context}
</context>

Question: {input}

If the answer is not in the context, just say:
"I don't know based on the provided documents."
""")


# ==============================
# VECTOR DB CREATION
# ==============================
def vector_embeddings():
    if "vector" not in st.session_state:

        st.session_state.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004"
        )

        st.session_state.loader = PyPDFDirectoryLoader("./pdf_files")
        st.session_state.docs = st.session_state.loader.load()

        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        st.session_state.final_docs = st.session_state.text_splitter.split_documents(
            st.session_state.docs
        )

        st.session_state.vector = FAISS.from_documents(
            st.session_state.final_docs,
            st.session_state.embeddings
        )


# ==============================
# BUTTON
# ==============================
if st.button("Create Vector Store"):
    vector_embeddings()
    st.success("Vector store created successfully!")


# ==============================
# USER INPUT
# ==============================
user_question = st.text_input("Ask a question from your documents:")


# ==============================
# 🔍 QA PIPELINE (MODERN)
# ==============================
if user_question:

    if "vector" not in st.session_state:
        st.warning("Please create the vector store first.")
        st.stop()

    retriever = st.session_state.vector.as_retriever()

    start = time.process_time()

    # Retrieve relevant docs
    docs = retriever.invoke(user_question)

    # Combine context
    context = "\n\n".join([doc.page_content for doc in docs])

    # LCEL chain
    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context": context,
        "input": user_question
    })

    end = time.process_time()

    # ==============================
    # OUTPUT
    # ==============================
    st.subheader("Answer")
    st.write(response)

    st.caption(f"Response time: {end - start:.2f} seconds")


    # ==============================
    # DOCUMENT CHUNKS
    # ==============================
    with st.expander("Document Similarity Search"):
        for i, doc in enumerate(docs):
            st.write(f"**Chunk {i+1}:**")
            st.write(doc.page_content)
            st.write("—" * 20)