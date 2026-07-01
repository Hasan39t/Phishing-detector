from __future__ import annotations

import logging
import re
from typing import Any, TypedDict

import streamlit as st
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from rag_store import embed_texts, get_collection

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


class WorkflowState(TypedDict, total=False):
    user_input: str
    extracted_data: str
    rag_context: str
    rag_used: bool
    system_prompt: str
    analysis: str
    verdict: str
    reasoning: str
    rag_candidates: list[dict[str, Any]]
    threshold: float


@st.cache_resource(show_spinner=False)
def get_llm() -> ChatOllama | None:
    try:
        return ChatOllama(model="phi4-mini", temperature=0, base_url="http://localhost:11434")
    except Exception:
        return None


def extract_data(state: WorkflowState) -> WorkflowState:
    text = state["user_input"].strip()
    urls = re.findall(r"https?://\S+", text)
    emails = re.findall(r"[\w.-]+@[\w.-]+\.\w+", text)
    signals = [word for word in ["urgent", "verify", "click", "suspended", "password", "reward", "gift", "invoice", "billing", "login"] if word.lower() in text.lower()]
    details = []
    details.append("URLs: " + ", ".join(urls) if urls else "URLs: none")
    details.append("Emails: " + ", ".join(emails) if emails else "Emails: none")
    details.append("Signals: " + ", ".join(signals) if signals else "Signals: none")
    return {**state, "extracted_data": "\n".join(details)}


def rag_retrieval(state: WorkflowState) -> WorkflowState:
    collection = get_collection()
    query_text = state["user_input"]
    threshold = float(state.get("threshold", 0.80))
    query_embedding = embed_texts([query_text])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=3, include=["documents", "metadatas", "distances"])

    candidates: list[dict[str, Any]] = []
    context_parts: list[str] = []
    if results.get("documents") and results["documents"][0]:
        for doc, meta, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            similarity = max(0.0, 1.0 - float(distance))
            candidates.append(
                {
                    "similarity": round(similarity, 2),
                    "type": meta.get("type", "Unknown"),
                    "threat_indicator": meta.get("threat_indicator", ""),
                    "phishing_tactic": meta.get("phishing_tactic", ""),
                    "text": doc,
                }
            )
            context_parts.append(
                f"- Type: {meta.get('type', 'Unknown')} | Threat: {meta.get('threat_indicator', '')} | Tactic: {meta.get('phishing_tactic', '')} | Text: {doc}"
            )

    top_similarity = candidates[0]["similarity"] if candidates else 0.0
    if top_similarity >= threshold and context_parts:
        return {
            **state,
            "rag_context": "\n".join(context_parts),
            "rag_used": True,
            "rag_candidates": candidates,
            "system_prompt": "We performed a database search and found highly similar known phishing attacks. Use this context to make your decision.",
        }

    return {
        **state,
        "rag_context": "",
        "rag_used": False,
        "rag_candidates": candidates,
        "system_prompt": "No known similar attacks were found in the database. Analyze the provided text strictly based on your internal cybersecurity knowledge.",
    }


def fallback_analysis(state: WorkflowState) -> tuple[str, str]:
    text = state["user_input"].lower()
    score = 0
    for token in ["urgent", "verify", "password", "click", "reward", "gift", "invoice", "billing", "login", "wire", "suspended", "free", "claim", "banned"]:
        if token in text:
            score += 1
    if re.search(r"https?://", text):
        score += 1
    if score >= 3:
        return "Phishing", "The message uses urgency, credential bait, or suspicious links that are typical of phishing attempts."
    return "Safe", "No strong phishing indicators were found in the supplied text."


def llm_analysis(state: WorkflowState) -> WorkflowState:
    extracted_data = state['extracted_data'].strip()
    if extracted_data == "URLs: none\nEmails: none\nSignals: none":
        extracted_data = "None"

    prompt = f"""{state['system_prompt']}

User input:
{state['user_input']}

Extracted data:
{extracted_data}

RAG context:
{state['rag_context'] if state['rag_context'] else 'None'}

Return exactly two lines:
Verdict: Safe or Phishing
Reasoning: one concise sentence."""

    llm = get_llm()
    if llm is None:
        verdict, reasoning = fallback_analysis(state)
        return {**state, "analysis": f"Verdict: {verdict}\nReasoning: {reasoning}"}

    try:
        response = llm.invoke(prompt)
        content = getattr(response, "content", str(response))
        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)
        return {**state, "analysis": content}
    except Exception:
        verdict, reasoning = fallback_analysis(state)
        return {**state, "analysis": f"Verdict: {verdict}\nReasoning: {reasoning}"}


def format_output(state: WorkflowState) -> WorkflowState:
    analysis = state.get("analysis", "")
    verdict = "Safe"
    reasoning = "No reasoning provided."

    verdict_match = re.search(r"verdict:\s*(safe|phishing)", analysis, re.IGNORECASE)
    if verdict_match:
        verdict = "Phishing" if verdict_match.group(1).lower() == "phishing" else "Safe"
    elif re.search(r"\bphishing\b", analysis, re.IGNORECASE):
        verdict = "Phishing"

    reasoning_match = re.search(r"reasoning:\s*(.+)", analysis, re.IGNORECASE | re.DOTALL)
    if reasoning_match:
        reasoning = re.sub(r"\s+", " ", reasoning_match.group(1)).strip()
    elif analysis.strip():
        lines = [line.strip() for line in analysis.strip().splitlines() if line.strip()]
        if len(lines) > 1:
            reasoning = " ".join(lines[1:])
        else:
            reasoning = lines[0]

    return {**state, "verdict": verdict, "reasoning": reasoning}


def build_graph():
    builder = StateGraph(WorkflowState)
    builder.add_node("extract_data", extract_data)
    builder.add_node("rag_retrieval", rag_retrieval)
    builder.add_node("llm_analysis", llm_analysis)
    builder.add_node("format_output", format_output)
    builder.set_entry_point("extract_data")
    builder.add_edge("extract_data", "rag_retrieval")
    builder.add_edge("rag_retrieval", "llm_analysis")
    builder.add_edge("llm_analysis", "format_output")
    builder.add_edge("format_output", END)
    return builder.compile()


workflow = build_graph()


def run_workflow(user_input: str, threshold: float = 0.80) -> dict[str, Any]:
    initial_state: WorkflowState = {
        "user_input": user_input,
        "extracted_data": "",
        "rag_context": "",
        "rag_used": False,
        "system_prompt": "",
        "analysis": "",
        "verdict": "Safe",
        "reasoning": "",
        "rag_candidates": [],
        "threshold": threshold,
    }
    return workflow.invoke(initial_state)


def render_ui() -> None:
    st.set_page_config(page_title="Phishing Detector", page_icon="🛡️", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #0f172a, #111827); color: #f8fafc; }
        .block-container { padding-top: 1.2rem; }
        .stTextArea textarea { min-height: 180px; }
        .stButton>button { border-radius: 10px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛡️ Real-Time Phishing Detector")
    st.caption("AI-assisted screening using LangGraph, RAG, and local LLM reasoning.")

    with st.sidebar:
        st.header("Detection")
        threshold = st.number_input(
            "Cosine similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.get("rag_threshold", 0.80)),
            step=0.01,
            format="%.2f",
        )
        st.session_state["rag_threshold"] = threshold
        st.markdown(
            "Use the DB Manager page for vector store maintenance:<br>\`streamlit run db_manager.py\`",
            unsafe_allow_html=True,
        )

    with st.form("scan_form"):
        user_input = st.text_area("Paste suspicious text, email, SMS, or URL", height=220)
        col1, col2 = st.columns([1, 1])
        with col1:
            submitted = st.form_submit_button("Scan Text", use_container_width=True)
        with col2:
            cleared = st.form_submit_button("Refresh / Clear", use_container_width=True)

    if cleared:
        st.session_state.pop("result", None)
        st.rerun()

    if submitted:
        if not user_input.strip():
            st.warning("Please enter some text to scan.")
        else:
            with st.spinner("Scanning the message..."):
                result = run_workflow(user_input, threshold=float(st.session_state.get("rag_threshold", 0.80)))
            st.session_state["result"] = result

    if "result" in st.session_state and st.session_state["result"]:
        result = st.session_state["result"]
        verdict = result.get("verdict", "Safe")
        reasoning = result.get("reasoning", "")
        extracted = result.get("extracted_data", "")
        rag_used = result.get("rag_used", False)
        rag_candidates = result.get("rag_candidates", [])

        if verdict == "Phishing":
            st.error(f"🚨 {verdict}")
        else:
            st.success(f"✅ {verdict}")

        st.subheader("Reasoning")
        st.write(reasoning)

        with st.expander("Details"):
            st.write("**Extracted data**")
            st.code(extracted)
            st.write(f"**RAG context used:** {'Yes' if rag_used else 'No'}")
            if rag_used:
                st.write("**Top matching candidates**")
                for item in rag_candidates:
                    st.markdown(
                        f"- Similarity: {item.get('similarity', 0):.2f} | Type: {item.get('type', 'Unknown')} | Threat: {item.get('threat_indicator', '')} | Tactic: {item.get('phishing_tactic', '')}"
                    )


if __name__ == "__main__":
    render_ui()
