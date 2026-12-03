try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import streamlit as st

st.set_page_config(
    page_title="FinSight RAG | Infosys FY26 Financial Intelligence",
    page_icon="📊",
    layout="wide"
)

api_key = ""
try:
    api_key = st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY") or ""
except Exception:
    pass

if not api_key:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

from rag_pipeline import get_retriever, get_llm, ask_finsight

@st.cache_resource(show_spinner="Loading Hybrid Retriever (ChromaDB + BM25) & Gemini LLM...")
def load_pipeline(_key_present: bool):
    retriever = get_retriever()
    llm = get_llm(temperature=0.2)
    return retriever, llm

# Sidebar
with st.sidebar:
    st.title("📊 FinSight RAG")
    st.caption("Infosys Integrated Annual Report 2025–26 (383 Pages)")
    st.divider()

    st.subheader("System Specs")
    st.markdown(
        "- **Index:** 2,222 semantic chunks\n"
        "- **Retrieval:** Hybrid (MiniLM-L6-v2 MMR + BM25)\n"
        "- **LLM:** Gemini 3.5 Flash-Lite (4-Model Fallback)\n"
        "- **Audit Score:** 5.00 / 5.00 Groundedness"
    )
    st.divider()

    st.subheader("Sample Financial Queries")
    sample_questions = [
        "What were Infosys's consolidated revenue, YoY growth (reported and constant currency), adjusted operating margin, and net profit for FY26 (2025-26)?",
        "How did Infosys's revenue distribute across geographic regions and business segments in FY26, and which business segment recorded the highest operating margin?",
        "What is Infosys's Capital Allocation Policy, and what were the details of the share buyback and dividend payouts declared in FY26?",
        "What are the six core value pools of the Infosys AI-First Value Framework, and how do Infosys Topaz Fabric and Infosys Topaz AI Next differ?"
    ]
    for idx, q in enumerate(sample_questions, 1):
        if st.button(f"Query {idx}: {q[:52]}...", key=f"sample_{idx}", use_container_width=True):
            st.session_state["selected_query"] = q

# Main Area
st.header("FinSight RAG — Enterprise Financial Q&A & Audit Assistant")
st.write("Ask verifiable questions grounded strictly in the **Infosys Integrated Annual Report 2025–26** with page-level citations.")

retriever, llm = load_pipeline(bool(api_key))

default_q = st.session_state.get("selected_query", "")
question = st.text_area(
    "Enter your financial, segment, governance, or AI strategy question:",
    value=default_q,
    height=90,
    placeholder="e.g., What was Infosys's free cash flow conversion and dividend payout in FY26?"
)

if st.button("Analyze Report", type="primary"):
    if not question.strip():
        st.warning("Please enter a question or select a sample query from the sidebar.")
    else:
        try:
            with st.spinner("Retrieving hybrid context and generating grounded answer..."):
                answer, docs = ask_finsight(question, retriever=retriever, llm=llm)

            st.subheader("Grounded Response")
            st.markdown(answer)

            if docs:
                st.divider()
                unique_pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
                st.caption(f"Retrieved {len(docs)} hybrid chunks across PDF pages: {unique_pages}")

                with st.expander("View Retrieved Source Excerpts (Audit Trail)"):
                    for i, doc in enumerate(docs, 1):
                        page_num = doc.metadata.get("page", 0) + 1
                        st.markdown(f"**Chunk {i} — Page {page_num}**")
                        st.text(doc.page_content)
                        st.divider()
        except Exception:
            st.error("Unable to generate a response right now. Please verify your API key in Streamlit Secrets or try again in a few seconds.")