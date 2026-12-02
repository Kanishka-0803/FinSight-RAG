import re
import pandas as pd
from rag_pipeline import get_retriever, get_llm, ask_finsight, extract_text

QUESTIONS = [
    "What were Infosys's consolidated revenue, YoY growth (reported and constant currency), adjusted operating margin, and net profit for fiscal year 2026?",
    "How did Infosys's revenue distribute across geographic regions and business segments in FY 2026, and which business segment recorded the highest operating margin?",
    "What is Infosys's Capital Allocation Policy, and what were the details of the share buyback and dividend payouts declared in fiscal 2026?",
    "What are the six core value pools of the Infosys AI-First Value Framework, and how do Infosys Topaz Fabric and Infosys Topaz AI Next differ?"
]

GROUNDEDNESS_PROMPT = """You are an objective financial audit evaluator rating AI-generated answers against retrieved excerpts from the Infosys Integrated Annual Report 2025-26.
Rate Groundedness from 1 to 5 (5 = completely grounded in context, 1 = hallucinated).
Briefly verify claims, then end with: {groundedness_score:X}"""

RELEVANCE_PROMPT = """You are an objective financial audit evaluator rating how completely an AI answer addresses all parts of the user's question based on the context.
Rate Relevance from 1 to 5 (5 = completely relevant, 1 = irrelevant).
Briefly evaluate completeness, then end with: {relevance_score:X}"""

def extract_score(text: str):
    match = re.search(r"\{[a-zA-Z_]+_score:\s*(\d)\}", text)
    if match:
        return int(match.group(1))
    fallback = re.search(r"\b([1-5])\b", text)
    return int(fallback.group(1)) if fallback else None

def run_evaluation():
    retriever = get_retriever()
    gen_llm = get_llm(temperature=0.2)
    judge_llm = get_llm(temperature=0.0)

    results = []
    for idx, q in enumerate(QUESTIONS, 1):
        print(f"\nEvaluating Question {idx}/{len(QUESTIONS)}...")
        ans, docs = ask_finsight(q, retriever, gen_llm)
        context = "\n\n".join([d.page_content for d in docs])

        user_payload = f"###Question\n{q}\n\n###Context\n{context}\n\n###Answer\n{ans}\n\nEvaluation:"
        g_eval = extract_text(judge_llm.invoke(f"{GROUNDEDNESS_PROMPT}\n\n{user_payload}"))
        r_eval = extract_text(judge_llm.invoke(f"{RELEVANCE_PROMPT}\n\n{user_payload}"))

        results.append({
            "question": q,
            "rag_response": ans,
            "groundedness_score": extract_score(g_eval),
            "relevance_score": extract_score(r_eval)
        })

    df = pd.DataFrame(results)
    df.to_csv("evaluation_results.csv", index=False)
    print("\n=== Evaluation Summary ===")
    print(df[["question", "groundedness_score", "relevance_score"]])
    print(f"\nAvg Groundedness: {df['groundedness_score'].mean():.2f}/5")
    print(f"Avg Relevance: {df['relevance_score'].mean():.2f}/5")

if __name__ == "__main__":
    run_evaluation()