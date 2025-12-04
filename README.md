# Support Tickets RAG Assistant

AI-powered Retrieval-Augmented Generation (RAG) application built using **LangChain**, **ChromaDB**, **MiniLM embeddings**, and **Gemini 2.5 Flash**, designed to answer support-related queries using information extracted from historical **support tickets PDF**.

**Live Demo (Hugging Face Space):**
[https://huggingface.co/spaces/Rajenderreddy2003/Support-Tickets-RAG-Assistant](https://huggingface.co/spaces/Rajenderreddy2003/Support-Tickets-RAG-Assistant)

---

# Project Overview

This RAG system processes a large dataset of support tickets stored in a PDF (e.g., Ticket IDs, issues, errors, resolutions) and enables users to query it like a Support QA Assistant.

The system:

* Loads & splits the support tickets PDF
* Converts text chunks into embeddings
* Stores vectors in a ChromaDB vector store
* Retrieves relevant chunks using MMR
* Uses Gemini 2.5 Flash to generate accurate, context-only answers
* Provides a Streamlit UI for real-time interaction

---

# Objective

* Convert historical support tickets into a **searchable knowledge base**
* Retrieve past resolutions to similar issues
* Answer user questions **only using contextual information**
* Reduce search effort for support engineers
* Build an end-to-end RAG system that is lightweight, fast, and accurate

---

# Problem Statement

Support agents deal with thousands of recurring issues:

* *Access denied*
* *Installer error 1603*
* *SMTP configuration*
* *Duplicate payments*
* *App crashes*
* *Slow dashboard*
* *Sync issues*

Manually searching past tickets is time-consuming.

This project builds a Support Ticket Assistant that retrieves and summarizes previous resolutions from your PDF corpus.
The PDF contains structured ticket descriptions, conversations, and resolutions, such as:

“Team members receive *Access denied* while downloading reports”
or
“Payment was declined but the card was charged twice”


The RAG system answers such queries instantly.

---

# System Architecture

```
support_tickets.pdf → PyPDFLoader
      ↓
RecursiveCharacterTextSplitter (chunk_size=400, overlap=70)
      ↓
MiniLM-L6-v2 Embeddings
      ↓
ChromaDB (persisted at /chroma_persist)
      ↓
Retriever (MMR, k=6, fetch_k=20)
      ↓
Gemini 2.5 Flash (temperature 0.2)
      ↓
Streamlit UI
```

---

# Project Structure

```
project/
│── app.py
│── support_tickets.pdf
│── chroma_persist/        # Auto-created
│── requirements.txt
│── README.md
```

---

# How the RAG Works

### **1. PDF Loading**

Using **PyPDFLoader** to extract all pages from the support tickets file.
(File: `support_tickets.pdf` )

---

### **2. Chunking**

Uses:

```
chunk_size = 400
chunk_overlap = 70
```

via `RecursiveCharacterTextSplitter`
This creates meaningful, overlapping chunks to preserve ticket context.

---

### **3. Embeddings**

Using:

```
sentence-transformers/all-MiniLM-L6-v2
```

MiniLM is chosen because it is:

* Fast
* CPU-friendly
* Highly accurate for semantic sentence-level tasks

---

### **4. Vector Store**

Uses **ChromaDB**, persisted to a folder:

```
/chroma_persist
```

On app start:

* If folder exists → loads existing vectors
* Else → creates and persists new embeddings

---

### **5. Retrieval**

Retrieval uses **MMR (Maximal Marginal Relevance)**:

```
search_type="mmr"
k=6
fetch_k=20
```

This ensures:

* Less redundancy
* More diverse relevant chunks

---

### **6. LLM Answering**

Uses **Gemini 2.5 Flash** with low temperature (0.2) for factual answers.

The system prompt forces:

* Context-only answers
* No hallucinations
* Multi-sentence detailed output

---

# Running Locally

### **1. Clone the repository**

```bash
git clone https://github.com/your-username/support-ticket-rag.git
cd support-ticket-rag
```

### **2. Install dependencies**

(from your uploaded requirements.txt )

```bash
pip install -r requirements.txt
```

### **3. Set your Google API key**

Mac/Linux:

```bash
export GOOGLE_API_KEY=YOUR_KEY
```

Windows (CMD):

```bash
set GOOGLE_API_KEY=YOUR_KEY
```

### **4. Run the app**

```bash
streamlit run app.py
```

---

# Technologies Used

| Component  | Technology                     |
| ---------- | ------------------------------ |
| UI         | Streamlit                      |
| Loader     | PyPDFLoader                    |
| Chunking   | RecursiveCharacterTextSplitter |
| Embeddings | MiniLM (sentence-transformers) |
| Vector DB  | ChromaDB                       |
| LLM        | Gemini 2.5 Flash               |
| Framework  | LangChain                      |

---

# Features

✔ Instant support-ticket-based Q&A
✔ Context-restricted answers (no hallucinations)
✔ Persistent vector store using ChromaDB
✔ Fast CPU inference using MiniLM
✔ MMR retrieval for diverse relevant results
✔ Lightweight and deployable (Hugging Face / Streamlit Cloud)
