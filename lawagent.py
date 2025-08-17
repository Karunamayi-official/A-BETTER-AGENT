# lawagent_streamlit.py
import os
import streamlit as st
from agno.agent import Agent
from agno.models.groq import Groq

# Optional tool import (DuckDuckGo) — fallback if not present
try:
    from agno.tools.duckduckgo import DuckDuckGoTools
    HAS_DUCK = True
except Exception:
    HAS_DUCK = False

# ----------------- Helpers -----------------
def safe_text(run_response):
    """Extract string content robustly from an Agent run response object."""
    try:
        if run_response is None:
            return ""
        for attr in ("content", "output_text", "text", "response"):
            if hasattr(run_response, attr):
                v = getattr(run_response, attr)
                if isinstance(v, str):
                    return v
                # nested
                if hasattr(v, "content"):
                    return getattr(v, "content") or str(v)
        return str(run_response)
    except Exception:
        return str(run_response)

def join_history_show():
    for msg in st.session_state.history:
        st.chat_message(msg["role"]).markdown(msg["content"])

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="⚖️ Citizen Legal Assistant (Agentic, laws-first)", layout="wide")
st.title("🛡️ Citizen Legal Assistant — Laws First + Agents")

with st.sidebar:
    st.header("Settings")
    CASE_TYPE = st.selectbox(
        "Select Case Type",
        [
            "Consumer Rights",
            "Criminal",
            "Civil",
            "Property Dispute",
            "Workplace Issue",
            "Family Law",
            "Other"
        ],
        index=0
    )
    MODEL_ID = st.selectbox("Groq Model", ["Gemma2-9b-It", "llama3-8b-8192", "llama3-70b-8192"])
    GROQ_KEY = st.text_input("GROQ API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))

if not GROQ_KEY:
    st.warning("Enter your GROQ API key in the sidebar to continue.")
    st.stop()

# ----------------- LLM & Agents -----------------
llm = Groq(id=MODEL_ID, api_key=GROQ_KEY)

# Law agent: always run first for every query
law_agent = Agent(
    name="LawCheckAgent",
    model=llm,
    instructions=(
        "Always start your response with the header 'Relevant Laws & Sections:'\n"
        "Given the CASE_TYPE and the user's facts, list the most relevant Indian Acts and exact sections, "
        "then for each section provide a plain-language explanation and a short remark on how it applies.\n"
        "After the list, provide a concise recommended next step (e.g., write to seller, file FIR, approach consumer forum)."
    )
)

# Document / Draft agent
doc_agent = Agent(
    name="DocAgent",
    model=llm,
    instructions=(
        "Produce a professional, ready-to-send complaint letter/email to the company or marketplace. "
        "Include placeholders for missing info (name, order no, dates). Keep tone firm but polite."
    )
)

# Guide / Filing steps agent
guide_agent = Agent(
    name="GuideAgent",
    model=llm,
    instructions=(
        "Provide step-by-step instructions for pursuing the chosen legal route in India (online portals, forms, required docs, approximate fees, timelines)."
    )
)

# Optional web agent if DuckDuckGo tool exists
web_agent = None
if HAS_DUCK:
    try:
        web_agent = Agent(
            name="WebAgent",
            model=llm,
            tools=[DuckDuckGoTools()],
            instructions="Search the web for corroborating sources; always include sources/links."
        )
    except Exception:
        web_agent = None

AGENTS = {
    "law": law_agent,
    "doc": doc_agent,
    "guide": guide_agent,
    "web": web_agent,
}

# ----------------- Session State -----------------
if "history" not in st.session_state:
    st.session_state.history = []

# show history at top
join_history_show()

# ----------------- User Input -----------------
user_input = st.chat_input(f"Describe your issue (case type: {CASE_TYPE}):")
if user_input:
    # append user message
    st.session_state.history.append({"role": "user", "content": f"({CASE_TYPE}) {user_input}"})
    st.chat_message("user").markdown(f"({CASE_TYPE}) {user_input}")

    # 1) ALWAYS run LawAgent first
    with st.spinner("🔎 Retrieving relevant laws & sections..."):
        try:
            law_prompt = (
                f"CASE_TYPE: {CASE_TYPE}\n"
                f"USER FACTS: {user_input}\n\n"
                "Now list Relevant Laws & Sections + plain-language explanation and a brief remark for each."
            )
            law_resp = law_agent.run(law_prompt)
            law_text = safe_text(law_resp).strip()
        except Exception as e:
            law_text = f"Error running LawCheckAgent: {e}"

    # display and save law output
    st.session_state.history.append({"role": "assistant", "content": law_text})
    st.chat_message("assistant").markdown(law_text)

    # 2) Give user choices for next action
    st.markdown("**Next action — choose one:**")
    choice = st.radio(
        "Choose what you'd like to do next:",
        ("Draft a letter to company/marketplace", "Proceed with consumer/court filing (guide)", "Do more research / web search")
    )

    if st.button("Proceed"):
        if choice == "Draft a letter to company/marketplace":
            with st.spinner("✍️ Drafting complaint letter..."):
                try:
                    # include laws so doc_agent can cite relevant sections if needed
                    doc_prompt = (
                        f"Use the following laws/remarks to prepare a complaint letter:\n\n{law_text}\n\n"
                        f"USER FACTS: {user_input}\n\n"
                        "Produce a professional complaint letter to the seller/marketplace. Include placeholders for missing values."
                    )
                    doc_resp = doc_agent.run(doc_prompt)
                    doc_text = safe_text(doc_resp).strip()
                except Exception as e:
                    doc_text = f"Error running DocAgent: {e}"

            st.session_state.history.append({"role": "assistant", "content": doc_text})
            st.chat_message("assistant").markdown(doc_text)

        elif choice == "Proceed with consumer/court filing (guide)":
            with st.spinner("📋 Preparing filing steps..."):
                try:
                    guide_prompt = (
                        f"Use the laws/remarks below to prepare step-by-step filing instructions:\n\n{law_text}\n\n"
                        f"USER FACTS: {user_input}\n\n"
                        "List exact portals, forms, documents required, estimated fees and recommended timeline."
                    )
                    guide_resp = guide_agent.run(guide_prompt)
                    guide_text = safe_text(guide_resp).strip()
                except Exception as e:
                    guide_text = f"Error running GuideAgent: {e}"

            st.session_state.history.append({"role": "assistant", "content": guide_text})
            st.chat_message("assistant").markdown(guide_text)

        else:  # More research / web search
            if web_agent is not None:
                with st.spinner("🌐 Running web searches..."):
                    try:
                        web_prompt = f"Search for authoritative sources related to:\nCASE_TYPE: {CASE_TYPE}\nFACTS: {user_input}\nReturn short summary and sources."
                        web_resp = web_agent.run(web_prompt)
                        web_text = safe_text(web_resp).strip()
                    except Exception as e:
                        web_text = f"Error running WebAgent: {e}"
            else:
                # fallback: ask law_agent for deeper analysis / citations
                with st.spinner("🔎 Doing deeper analysis (no web tool available)..."):
                    try:
                        web_text = law_agent.run(
                            f"DEEP DIVE using laws: {law_text}\n\nUser facts: {user_input}\n\nProvide additional citations or examples."
                        ).content
                    except Exception as e:
                        web_text = f"No web tool available. Error: {e}"

            st.session_state.history.append({"role": "assistant", "content": web_text})
            st.chat_message("assistant").markdown(web_text)

# ----------------- Show updated history -----------------
st.markdown("---")
join_history_show()
