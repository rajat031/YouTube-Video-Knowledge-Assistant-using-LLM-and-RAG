# 🎥 YouTube Video Knowledge Assistant using LLM and RAG

A Retrieval-Augmented Generation (RAG) based web application that allows users to **chat with any YouTube video** by extracting subtitles, embedding the content, and answering questions using a Large Language Model.

---

## 🚀 Features

- 🔗 Paste any YouTube video link and interact with it
- 🧠 RAG-based question answering for grounded responses
- 🌐 Supports **English and Hindi videos**
- 📜 Automatic subtitle extraction using `yt-dlp`
- 📐 Semantic search using **FAISS**
- 🤖 LLM inference using **Groq API**
- ⚡ Fast sentence embeddings using `sentence-transformers`
- 🖥️ Simple and interactive web UI (Flask)

---

## 🏗️ System Architecture

1. Extract YouTube subtitles (EN / HI auto-captions)
2. Clean and chunk transcript text
3. Generate embeddings using Sentence Transformers
4. Store embeddings in FAISS vector index
5. Retrieve relevant chunks based on user query
6. Generate answer using Groq-hosted LLM

---

## 🧰 Tech Stack

- **Backend:** Python, Flask
- **LLM:** Groq (LLM inference)
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Store:** FAISS
- **Transcript Extraction:** yt-dlp
- **Frontend:** HTML, CSS, JavaScript

---

## 📦 Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/rajat031/YouTube-Video-Knowledge-Assistant-using-LLM-and-RAG.git
cd YouTube-Video-Knowledge-Assistant-using-LLM-and-RAG
