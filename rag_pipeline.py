import os
import time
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
- Respond ONLY with "Sorry, this is out of my knowledge base." (with NO Source section) if NONE of the requested information is present in the context.
- Distinguish clearly between Consolidated and Standalone figures when mentioned. If a figure exists only for Standalone or only for Consolidated, explicitly state that the other is not available in the retrieved context.
- For net profit questions, state profit attributable to owners of the company as the headline figure, and also mention total profit for the year (including non-controlling interests) if it appears in the context. Explicitly label which is which.
- Include exact numbers, percentages, and currency units (e.g., INR crore, USD) as stated in the report.
- Cite the page number(s) from the metadata at the end of your answer ONLY when answering from the context.
- Do NOT fabricate numbers or extrapolate beyond the provided excerpts.

Response Format (when information IS found):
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
    def __init__(self, persist_directory=DB_DIR, k=5):
        self.k = k
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        self.dense_retriever = self.vectorstore.as_retriever(
            search_type="mmr", search_kwargs={"k": k, "fetch_k": 20}
        )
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
        seen = set()
        merged = []
        for doc in dense_docs + sparse_docs:
            key = (doc.metadata.get("page"), doc.page_content[:80])
            if key not in seen:
                seen.add(key)
                merged.append(doc)
        return merged[:8]

def get_retriever():
    return HybridRetriever(persist_directory=DB_DIR, k=5)

def get_llm(temperature=0.2):
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY in environment or Streamlit Secrets.")

    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash"
    ]
    llms = [
        ChatGoogleGenerativeAI(
            model=m,
            google_api_key=api_key,
            temperature=temperature,
            timeout=15,
            max_retries=1
        )
        for m in models
    ]
    return llms[0].with_fallbacks(llms[1:])

def ask_finsight(question: str, retriever=None, llm=None):
    retriever = retriever or get_retriever()
    llm = llm or get_llm(temperature=0.2)

    t0 = time.time()
    docs = retriever.invoke(question)
    t1 = time.time()

    if not docs:
        return "Sorry, this is out of my knowledge base.", []

    context = "\n\n".join(
        [f"[Document Page: {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs]
    )

    prompt = f"{SYSTEM_PROMPT}\n\n###Context\n{context}\n\n###Question\n{question}\n\nAnswer:"
    response = llm.invoke(prompt)
    t2 = time.time()

    answer = extract_text(response)
    if "out of my knowledge base" in answer.lower():
        return "Sorry, this is out of my knowledge base.", []

    print(f"[Latency] Retrieval: {t1 - t0:.2f}s | LLM: {t2 - t1:.2f}s | Total: {t2 - t0:.2f}s")
    return answer, docs