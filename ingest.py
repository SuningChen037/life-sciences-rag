"""
Load PDFs from ./pdfs/, split into chunks, embed, and persist to Chroma.
Run once (or re-run when you add new PDFs).
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PDF_DIR = Path("pdfs")
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_pdfs(pdf_dir: Path) -> list:
    docs = []
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in '{pdf_dir}/'. Add your medicine development PDFs there.")
    for path in pdf_files:
        print(f"Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        docs.extend(loader.load())
    print(f"Loaded {len(docs)} pages from {len(pdf_files)} PDF(s).")
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def build_vectorstore(chunks: list) -> Chroma:
    print(f"Embedding with '{EMBED_MODEL}' (downloads on first run)…")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Vectorstore saved to '{CHROMA_DIR}/'.")
    return vectorstore


if __name__ == "__main__":
    docs = load_pdfs(PDF_DIR)
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("Ingestion complete. Run query.py to ask questions.")
