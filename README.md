# FinSight RAG: Enterprise Financial & Strategic Intelligence System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG_Pipeline-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)](https://www.trychroma.com/)
[![LLaMA-2](https://img.shields.io/badge/LLaMA--2--13B-GGUF_Quantized-purple)](https://huggingface.co/TheBloke/Llama-2-13B-chat-GGUF)
[![CUDA](https://img.shields.io/badge/CUDA-T4_GPU_Accelerated-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

**FinSight RAG** is an evidence-grounded Retrieval-Augmented Generation (RAG) system built to analyze dense corporate disclosures and extract verifiable financial metrics, segmental performance, capital allocation policies, and enterprise AI strategy from multi-hundred-page annual reports.

Using the **Infosys Integrated Annual Report 2025–26** (383 pages) as its primary knowledge base, FinSight RAG eliminates temporal knowledge-cutoff hallucinations by combining semantic vector retrieval with a GPU-accelerated quantized **LLaMA-2-13B** model, strict source-citation guardrails, and an automated **LLM-as-a-Judge** audit framework.

---

## Key Features

* **End-to-End Corporate Filing Ingestion:** Parses a 383-page PDF disclosure using `PyMuPDFLoader`, strips recurring header/footer noise, and preserves 1-indexed document page metadata for audit traceability.
* **Table-Preserving Semantic Chunking:** Splits text into 2,222 overlapping chunks (`chunk_size=700`, `chunk_overlap=100`) to keep multi-column financial tables and footnotes intact.
* **Dense Semantic Retrieval:** Generates embeddings with `sentence-transformers/all-MiniLM-L6-v2` and indexes them in a persistent local **ChromaDB** vector store (`top-k = 5`).
* **Evidence-Grounded Financial Generation:** Enforces strict prompt guardrails (`temperature=0.2`) requiring exact currency units (`INR crore`, `USD`), clear separation between **Standalone** and **Consolidated** figures, and explicit page citations—falling back to `"Sorry, this is out of my knowledge base."` when evidence is absent.
* **Automated LLM-as-a-Judge Evaluation:** Uses LLaMA-2-13B (`temperature=0`) as an independent financial audit rater to score every RAG output on a **1–5 scale** for **Groundedness** and **Relevance**, parsing results into structured Pandas benchmark tables.

---

## System Architecture

```text
Infosys Integrated Annual Report (383-Page PDF)
       │
       ▼
[1. Ingestion & Cleaning] ──► PyMuPDFLoader + Regex Header/Footer Cleanup
       │
       ▼
[2. Semantic Chunking]    ──► RecursiveCharacterTextSplitter (700 chars / 100 overlap)
       │                      └─► Preserves 1-indexed Page Metadata
       ▼
[3. Vector Indexing]      ──► HuggingFace (all-MiniLM-L6-v2) ──► ChromaDB (./infosys_chroma_db)
       │
       ▼
[4. Retrieval & RAG]      ──► Top-5 Similarity Search + Financial Guardrail Prompt
       │                      └─► Quantized LLaMA-2-13B (Q5_K_M GGUF via llama-cpp-python on T4 GPU)
       ▼
[5. Automated Audit]      ──► LLM-as-a-Judge (Groundedness & Relevance 1–5 Scores) ──► Pandas Report
```

---

## Benchmark Financial & Strategic Queries

The system is evaluated across four core analyst workflows comparing a standalone prompt-engineered baseline against the grounded RAG pipeline:

1. **Revenue & Profitability:** *"What were Infosys's consolidated revenue, YoY growth (reported and constant currency), adjusted operating margin, and net profit for fiscal year 2026?"*
2. **Segment & Geographic Performance:** *"How did Infosys's revenue distribute across geographic regions and business segments in FY 2026, and which business segment recorded the highest operating margin?"*
3. **Capital Allocation & Shareholder Returns:** *"What is Infosys's Capital Allocation Policy, and what were the details of the share buyback and dividend payouts declared in fiscal 2026?"*
4. **Enterprise AI Strategy:** *"What are the six core value pools of the Infosys AI-First Value Framework, and how do Infosys Topaz Fabric and Infosys Topaz AI Next differ?"*

---

## Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **LLM & Inference** | `Llama-2-13B-chat` (`Q5_K_M.gguf`), `llama-cpp-python` | Local 40-layer GPU-offloaded inference (`n_ctx=4096`) |
| **Orchestration** | `LangChain` (`langchain-community`, `langchain-huggingface`) | Document loading, text splitting, and retriever pipelines |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Dense vector representation of financial text chunks |
| **Vector Database** | `ChromaDB` | Persistent local vector storage and cosine similarity search |
| **PDF Parsing** | `PyMuPDF` (`fitz`) | High-speed text and metadata extraction across 383 pages |
| **Evaluation & Data** | `Pandas`, `Regex` | Automated LLM-as-a-Judge score extraction and reporting |

---

## Getting Started (Google Colab / GPU Environment)

### 1. Prerequisites
* Google Colab runtime with **T4 GPU** enabled (`Runtime -> Change runtime type -> T4 GPU`).
* Place the `infosys-ar-26.pdf` file in your Google Drive (default path: `/content/drive/MyDrive/GenAI/RAG_Project/infosys-ar-26.pdf`).

### 2. Installation
Run the installation cell with CUDA support enabled for `llama-cpp-python`:

```bash
pip install -q langchain-community langchain chromadb pymupdf tiktoken \
               langchain-huggingface sentence-transformers huggingface-hub \
               diskcache "numpy<2.5"

CMAKE_ARGS="-DGGML_CUDA=on" pip install -q --no-cache-dir --upgrade --force-reinstall --no-deps llama-cpp-python
```
*(Restart the Colab session after installation so the compiled CUDA shared libraries load cleanly.)*

### 3. Execution Flow
1. **Load Quantized LLaMA-2-13B:** Downloads `llama-2-13b-chat.Q5_K_M.gguf` from Hugging Face Hub and offloads all 40 transformer layers to the T4 GPU (`n_gpu_layers=-1`).
2. **Run Baseline Comparison:** Evaluates the four benchmark questions without retrieval to demonstrate temporal knowledge-cutoff gaps.
3. **Build Chroma Vector Store:** Ingests the 383-page PDF, cleans headers, splits into 2,222 chunks, and builds `./infosys_chroma_db`.
4. **Run RAG Q&A & LLM-as-a-Judge:** Generates page-cited financial answers and computes automated Groundedness and Relevance scores.

---

## Future Enhancements

* **Hybrid Search (Dense + BM25):** Combine `all-MiniLM-L6-v2` semantic embeddings with sparse BM25 keyword retrieval to boost exact-match precision on financial ratios, ticker codes, and footnote tables.
* **Layout-Aware Table Parsing:** Integrate Markdown table extraction so complex multi-year balance sheets and cash flow schedules retain row-column alignment during chunking.
* **Interactive Analyst UI:** Wrap the retriever and generator in a Streamlit dashboard with clickable PDF page previews.
