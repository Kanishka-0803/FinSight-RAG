# FinSight RAG — Financial Report Q&A & Audit System

An end-to-end Retrieval-Augmented Generation (RAG) pipeline built to extract verifiable financial metrics, segment performance, capital allocation policies, and AI strategy insights from the **Infosys Integrated Annual Report 2025–26** (383 pages).

## Architecture
- **Document Parsing & Chunking:** PyMuPDF (`PyMuPDFLoader`) with header regex cleaning and `RecursiveCharacterTextSplitter` (700-character chunks, 100-character overlap; 2,222 indexed chunks).
- **Hybrid Retrieval:** Combines dense semantic search via `sentence-transformers/all-MiniLM-L6-v2` + **ChromaDB** (MMR, `fetch_k=25`) with sparse keyword retrieval via **BM25** (`rank_bm25`) to capture both conceptual narratives and exact financial tables.
- **Grounded Generation:** Google **Gemini 3.7 Flash** (with automatic fallback to **Gemini 3.5 Flash**) constrained by strict system prompts requiring currency/unit precision, consolidated vs. standalone distinction, and page-level citations.
- **Automated Evaluation:** LLM-as-a-Judge auditing framework scoring Groundedness and Relevance on a 1–5 scale (`evaluation_results.csv`).

## Benchmark Results
| Metric | Score |
| :--- | :--- |
| **Average Groundedness** | **5.00 / 5.00** |
| **Average Relevance** | **5.00 / 5.00** |

## Setup & Usage
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt