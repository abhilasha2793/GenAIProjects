"""
=========================================================
📌 RAG INGESTION PIPELINE (STABLE VERSION)
=========================================================

PDF → Chunking → Embeddings → Chroma Vector DB
=========================================================
"""

import os

# -----------------------------
# 🔧 ENV (disable telemetry)
# -----------------------------
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"


# -----------------------------
# 📦 IMPORTS
# -----------------------------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# -----------------------------
# 📁 PATHS
# -----------------------------
DATA_PATH = "data"
VECTOR_DB_PATH = "vector_db"


# -----------------------------
# 📄 LOAD PDFs
# -----------------------------
def load_pdfs():
    docs = []

    print("\n📥 Loading PDFs...")

    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            path = os.path.join(DATA_PATH, file)

            loader = PyPDFLoader(path)
            pages = loader.load()

            for p in pages:
                p.metadata["source"] = file

            docs.extend(pages)

    print(f"✅ Pages loaded: {len(docs)}")
    return docs


# -----------------------------
# ✂️ CHUNKING
# -----------------------------
def split_docs(docs):
    print("\n✂️ Splitting text...")

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    print(f"✅ Chunks created: {len(chunks)}")
    return chunks


# -----------------------------
# 🧠 EMBEDDINGS
# -----------------------------
def get_embeddings():
    print("\n🧠 Loading embeddings...")

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------------
# 🗄️ VECTOR DB
# -----------------------------
def create_db(chunks, embeddings):
    print("\n🗄️ Creating Chroma DB...")

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    print("🎉 Vector DB created successfully!")
    return db


# -----------------------------
# 🚀 MAIN
# -----------------------------
if __name__ == "__main__":
    docs = load_pdfs()
    chunks = split_docs(docs)
    embeddings = get_embeddings()
    create_db(chunks, embeddings)