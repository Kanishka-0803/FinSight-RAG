import os
os.environ["HF_HUB_OFFLINE"] = "1"

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

load_dotenv()

DB_DIR = "./chroma_db"

SYSTEM_PROMPT = """You are an AI financial and business intelligence analyst supporting analysts, auditors, and leadership teams with accurate, evidence-based answers derived strictly from the Infosys Integrated Annual Report 2025-26.

Rules:
- Answer ONLY using facts, figures, and statements present in the provided context.
- If the context contains partial information for a multi-part question, provide all metrics that ARE present in the context and clearly state which specific sub-metric is not mentioned in the retrieved excerpts.
- Respond ONLY with "Sorry, this is out of my knowledge base." if NONE of the requested information is present in the context.
- Distinguish clearly between Consolidated and Standalone figures when mentioned.
- Include exact numbers, percentages, and currency units (e.g., INR crore, USD) as stated in the report.
- Cite the page number(s) from the metadata at the end of your answer.
- Do NOT fabricate numbers or extrapolate beyond the provided excerpts.

Response Format:
Answer:
[Concise, structured answer grounded in the context]

Source:
[Infosys Integrated Annual Report 2025-26, Page(s) X]
"""

def extract_text(response) -> str:
    if isinstance(response.content, str):
        return response.content.strip()
    if isinstance(response.content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in response.content
            if not isinstance(block, dict) or block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return str(response.content).strip()

class HybridRetriever:
    def __init__(self, persist_directory=DB_DIR, k=8):
        self.k = k
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        self.dense_retriever = self.vectorstore.as_retriever(
            search_type="mmr", search_kwargs={"k": k, "fetch_k": 25}
        )
        # Build BM25 keyword retriever directly from stored Chroma chunks
        stored = self.vectorstore.get(include=["documents", "metadatas"])
        all_docs = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]
        self.bm25_retriever = BM25Retriever.from_documents(all_docs)
        self.bm25_retriever.k = k

    def invoke(self, query: str):
        dense_docs = self.dense_retriever.invoke(query)
        sparse_docs = self.bm25_retriever.invoke(query)
        # Deduplicate while preserving top results from both dense + keyword search
        seen = set()
        merged = []
        for doc in dense_docs + sparse_docs:
            key = (doc.metadata.get("page"), doc.page_content[:80])
            if key not in seen:
                seen.add(key)
                merged.append(doc)
        return merged[:12]

def get_retriever():
    return HybridRetriever(persist_directory=DB_DIR, k=8)

def get_llm(temperature=0.2):
    primary = ChatGoogleGenerativeAI(
        model="gemini-3.7-flash",
        temperature=temperature,
        timeout=30,
        max_retries=2
    )
    fallback = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=temperature,
        timeout=30,
        max_retries=2
    )
    return primary.with_fallbacks([fallback])

def ask_finsight(question: str, retriever=None, llm=None):
    retriever = retriever or get_retriever()
    llm = llm or get_llm(temperature=0.2)

    print("1. Retrieving top chunks (Dense + BM25 Hybrid)...")
    docs = retriever.invoke(question)
    if not docs:
        return "Sorry, this is out of my knowledge base.", []

    pages = [d.metadata.get("page", 0) + 1 for d in docs]
    print(f"   -> Retrieved pages: {pages}")

    context = "\n\n".join(
        [f"[Document Page: {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs]
    )

    prompt = f"{SYSTEM_PROMPT}\n\n###Context\n{context}\n\n###Question\n{question}\n\nAnswer:"
    print("2. Calling Gemini API...")
    response = llm.invoke(prompt)
    return extract_text(response), docs

if __name__ == "__main__":
    test_q = "What were Infosys's consolidated revenue, YoY growth (reported and constant currency), adjusted operating margin, and net profit for FY26 (2025-26)?"
    print("Querying FinSight RAG...\n")
    answer, _ = ask_finsight(test_q)
    print("\n" + answer)