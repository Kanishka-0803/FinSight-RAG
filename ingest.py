import os
import re
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_PATH = os.path.join("data", "infosys-ar-26.pdf")
DB_DIR = "./chroma_db"

def clean_page_content(text: str) -> str:
    text = re.sub(r"Infosys Integrated Annual Report 2025-26", "", text, flags=re.IGNORECASE)
    return "\n".join([line.strip() for line in text.splitlines() if line.strip()])

def build_vector_store():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}. Please place infosys-ar-26.pdf inside the data/ folder.")

    print("1/4 Loading PDF...")
    loader = PyMuPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"    -> Total pages loaded: {len(documents)}")

    print("2/4 Cleaning headers and splitting into semantic chunks...")
    for page in documents:
        page.page_content = clean_page_content(page.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        length_function=len
    )
    chunks = splitter.split_documents(documents)
    print(f"    -> Total chunks created: {len(chunks)}")

    print("3/4 Loading local embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("4/4 Indexing chunks into ChromaDB (this takes ~30–60 seconds)...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f"Done! Vector store saved to {DB_DIR}")

if __name__ == "__main__":
    build_vector_store()