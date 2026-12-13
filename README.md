# Enterprise RAG Knowledge Assistant

A full-stack Retrieval-Augmented Generation (RAG) web application for grounded enterprise document Q&A, built with **FastAPI**, **LangChain**, **ChromaDB**, and **Google Gemini 3.5 Flash-Lite**.

Upload internal policy manuals, onboarding handbooks, or technical resumes, index them into a persistent vector store, and query them with verifiable page-level citations and response telemetry.

---

## Architecture & Pipeline

```text
PDF Upload ──▶ PyPDFLoader ──▶ RecursiveCharacterTextSplitter (1000 chars / 200 overlap)
                                              │
                                              ▼
                                 gemini-embedding-001 Vectors
                                              │
                                              ▼
                                    ChromaDB Vector Store
                                              │
User Query ──▶ Similarity Search (Top-K) ─────┴──▶ Grounded Prompt ──▶ Gemini 3.5 Flash-Lite ──▶ Cited Answer + Evidence Cards
```

---

## Key Features

* **Semantic PDF Ingestion:** Parses multi-page PDFs, splits content into overlapping context windows, and persists embeddings locally in ChromaDB.
* **Grounded Zero-Hallucination Prompting:** Restricts model responses strictly to retrieved vector context and explicitly flags when information is absent from indexed documents.
* **Interactive Citation Evidence Inspector:** Displays clickable `[1] filename · p.X` badges alongside an evidence drawer showing exact retrieved text snippets and page numbers.
* **Obsidian & Gold Executive UI:** 3-pane workspace featuring drag-and-drop PDF indexing, Markdown formatting, one-click sample prompts, response latency metrics (`ms`), and clipboard copy controls.

---

## Tech Stack

* **Backend:** Python, FastAPI, Uvicorn, Pydantic
* **AI & Orchestration:** LangChain, Google Gemini (`gemini-3.5-flash-lite`), Google Embeddings (`gemini-embedding-001`)
* **Vector Database:** ChromaDB (local persistent storage)
* **Frontend:** Vanilla HTML5, CSS3, JavaScript (3-pane responsive workspace)

---

## Project Structure

```text
enterprise-rag-assistant/
├── backend/
│   ├── __init__.py
│   ├── ingest.py          # PDF loading, text chunking, and ChromaDB embedding pipeline
│   ├── main.py            # FastAPI routes (/upload, /ask, and frontend serving)
│   └── rag_pipeline.py    # Top-K similarity search, grounded prompt chain, and citation formatting
├── frontend/
│   └── index.html         # Obsidian & Gold 3-pane executive web interface
├── .env.example           # Environment variable template
├── .gitattributes         # Linguist configuration
├── .gitignore
└── requirements.txt
```

---

## Local Setup & Quickstart

1. **Clone the repository**
   ```bash
   git clone [https://github.com/kazyj178-beep/enterprise-rag-assistant.git](https://github.com/kazyj178-beep/enterprise-rag-assistant.git)
   cd enterprise-rag-assistant
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key**
   Create a `.env` file in the project root (see `.env.example`):
   ```env
   GEMINI_API_KEY=your_google_ai_studio_api_key_here
   ```

5. **Start the FastAPI server**
   ```bash
   uvicorn backend.main:app --reload
   ```
   Open **`http://127.0.0.1:8000/`** in your browser to upload PDFs and ask grounded questions.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web workspace |
| `POST` | `/upload` | Accepts a `.pdf` file, splits it into chunks, and indexes embeddings into ChromaDB |
| `POST` | `/ask` | Accepts `{"question": "..."}` and returns `{"answer": "...", "sources": [...]}` |
