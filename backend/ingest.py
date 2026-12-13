import os
from pathlib import Path
from dotenv import dotenv_values
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
CHROMA_DIR = "./chroma_db"

def get_api_key() -> str:
    if ENV_PATH.exists():
        config = dotenv_values(ENV_PATH)
        cleaned = {k.lstrip("\ufeff").strip(): (v or "").strip() for k, v in config.items() if k}
        if cleaned.get("GEMINI_API_KEY"):
            return cleaned["GEMINI_API_KEY"]
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key.strip()
    raise ValueError(f"GEMINI_API_KEY missing in {ENV_PATH}")

def ingest_documents(docs_dir: str = "./sample_docs") -> int:
    api_key = get_api_key()
    path = Path(docs_dir)
    documents = []

    for pdf_file in path.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())

    if not documents:
        raise ValueError(f"No PDF files found in {docs_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No selectable text extracted from PDF.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    return len(chunks)