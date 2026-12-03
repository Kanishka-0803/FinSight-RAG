# FinSight RAG

**Verifiable Financial Intelligence & Audit System for the Infosys Integrated Annual Report 2025–26**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Hybrid_RAG-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00)
![Gemini](https://img.shields.io/badge/Gemini-3.7_Flash-4285F4?logo=google&logoColor=white)
![Audit Score](https://img.shields.io/badge/Audit_Score-5.00%2F5.00-2EA44F)

FinSight RAG is a Retrieval-Augmented Generation (RAG) pipeline built to extract grounded financial metrics, segment breakdowns, capital allocation policies, and AI strategy insights from the **383-page Infosys Integrated Annual Report 2025–26**.

**Live App:** [https://finsight-rag-01.streamlit.app/](https://finsight-rag-01.streamlit.app/)

![FinSight RAG Interface](demo_ui.png)

---

## Highlights

* **Hybrid Retrieval (Dense + Sparse):** Combines semantic search (`all-MiniLM-L6-v2` + ChromaDB MMR) with keyword search (`BM25`) across **2,222 indexed chunks** to retrieve both narrative explanations and financial tables.
* **Strict Financial Guardrails:** Answers strictly from retrieved excerpts with exact currency/unit formatting (`₹ crore`, `US$`), Consolidated vs. Standalone clarity, and page-level citations.
* **Resilient Inference:** Powered by **Gemini 3.7 Flash** with automatic fallback routing to **Gemini 3.5 Flash**.
* **Automated LLM-as-a-Judge Audit:** Evaluates multi-hop queries on **Groundedness** and **Relevance** (1–5 scale) and exports results to `evaluation_results.csv`.

---

## Benchmark Results

| Evaluation Query | Groundedness | Relevance |
| :--- | :---: | :---: |
| FY26 Consolidated Revenue, YoY Growth (Reported & CC), Operating Margin & Net Profit | 5 / 5 | 5 / 5 |
| Geographic & Business Segment Revenue Distribution and Highest Operating Margin | 5 / 5 | 5 / 5 |
| Capital Allocation Policy, Share Buyback & FY26 Dividend Payouts | 5 / 5 | 5 / 5 |
| Infosys AI-First Value Framework & Topaz Fabric vs. Topaz AI Next | 5 / 5 | 5 / 5 |
| **Average Score** | **5.00 / 5.00** | **5.00 / 5.00** |

---

## Project Structure

```text
FinSight-RAG/
├── data/                    # Place infosys-ar-26.pdf here (ignored by Git)
├── chroma_db/               # Local ChromaDB vector store (ignored by Git)
├── ingest.py                # PDF parsing, text cleaning, chunking & indexing
├── rag_pipeline.py          # Hybrid retriever (MMR + BM25) & Gemini QA chain
├── evaluate.py              # Benchmark runner & LLM-as-a-Judge evaluator
├── evaluation_results.csv   # Saved benchmark responses and audit scores
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation