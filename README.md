# 📄 RAG Document Q&A System

An AI-powered Document Question Answering application built using **Retrieval-Augmented Generation (RAG)** and **Streamlit**. This project allows users to upload documents and ask natural language questions to get accurate, context-aware answers.

---

## 🚀 Features

- 📂 Upload and process documents (PDF/Text)
- 🤖 Ask questions in natural language
- 🧠 RAG-based intelligent retrieval system
- 💬 Context-aware responses using LLMs
- 🎨 Simple and interactive Streamlit UI

---

## 🏗️ Tech Stack

- Python 🐍
- Streamlit 🎈
- LangChain / LLMs 🤖
- RAG (Retrieval-Augmented Generation)
- Vector Database (if used: FAISS / Chroma)

---

## 📌 How It Works

1. User uploads a document  
2. Text is extracted and split into chunks  
3. Embeddings are created and stored in vector database  
4. User asks a question  
5. Relevant chunks are retrieved using similarity search  
6. LLM generates final answer based on retrieved context  

---

## 🖥️ Installation

```bash
git clone https://github.com/AzlanFaisalRaj/RAG-Document-QA-System.git
cd RAG-Document-QA-System

pip install -r requirements.txt

streamlit run app.py
