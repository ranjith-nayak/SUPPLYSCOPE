import json
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import streamlit as st  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "streamlit is required to run this app. Install the project dependencies first."
    ) from exc

from dotenv import load_dotenv

# Read GEMINI_API_KEY from a local .env file before the engines start.
load_dotenv(Path(__file__).resolve().parent / ".env")

from demo_guard import DemoGuard, debug_enabled, friendly_error
from Dataset.gemini_query_engine import GeminiQueryEngine
from Dataset.data_manager import SupplyScopeData
from Dataset.Investigation.investigation_engine import SupplyScopeInvestigationEngine
from Dataset.Investigation.root_cause_engine import SupplyScopeRootCauseEngine
from Dataset.Document_Intelligence.document_qa_engine import SupplyScopeDocumentQAEngine


# ============================================================
# SUPPLYSCOPE | Conversational Supply Chain Intelligence
# ============================================================

st.set_page_config(
    page_title="SUPPLYSCOPE | Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="auto",
)

# On Streamlit Community Cloud the settings live in the app's Secrets box.
try:
    for _name in ("GEMINI_API_KEY", "DEMO_SESSION_LIMIT", "DEMO_DAILY_LIMIT"):
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name]).strip()
except FileNotFoundError:
    pass  # No secrets file: running locally with .env.

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg: #08111f;
        --panel: #0d1a2b;
        --panel-2: #112239;
        --line: rgba(148, 176, 210, .16);
        --text: #eaf2ff;
        --muted: #91a4bf;
        --accent: #45e0c1;
        --accent-2: #69a9ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(40, 119, 156, .17), transparent 38%),
            radial-gradient(ellipse at 95% 8%, rgba(47, 91, 169, .16), transparent 30%),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 17, 31, .72);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1727 0%, #091321 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    .block-container {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 7rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.035em;
        color: var(--text);
    }
    p, li, label { color: #c7d5e8; }
    [data-testid="stCaptionContainer"] p { color: var(--muted); }
    .brand-row { display:flex; align-items:center; gap:12px; margin: 0 0 24px 0; }
    .brand-mark {
        width:44px; height:44px; display:flex; align-items:center; justify-content:center;
        border-radius:14px; font-size:22px; color:#06151b;
        background:linear-gradient(135deg, #45e0c1, #7bc8ff);
        box-shadow:0 8px 28px rgba(69,224,193,.16);
    }
    .brand-name { font-family:'Space Grotesk',sans-serif; font-size:21px; font-weight:700; letter-spacing:.08em; }
    .brand-sub { font-size:10px; letter-spacing:.17em; color:var(--muted); text-transform:uppercase; margin-top:2px; }
    .eyebrow {
        color: var(--accent); text-transform:uppercase; font-size:11px; font-weight:700;
        letter-spacing:.19em; margin-bottom:10px;
    }
    .hero-title {
        font-family:'Space Grotesk',sans-serif; font-size:clamp(30px, 4vw, 48px);
        line-height:1.08; letter-spacing:-.055em; font-weight:700; margin:0;
        color:#f0f6ff;
    }
    .hero-title span {
        background:linear-gradient(90deg, #45e0c1, #8bc5ff);
        -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .hero-copy { max-width:720px; color:#9fb1c9; font-size:15px; line-height:1.7; margin-top:15px; }
    .status-pill {
        display:inline-flex; align-items:center; gap:8px; border:1px solid rgba(69,224,193,.25);
        color:#a7f4e4; background:rgba(69,224,193,.07); padding:7px 11px; border-radius:99px;
        font-size:11px; font-weight:600; letter-spacing:.04em;
    }
    .status-dot { width:7px; height:7px; border-radius:50%; background:#45e0c1; box-shadow:0 0 12px #45e0c1; }
    .metric-card {
        background:linear-gradient(145deg, rgba(17,34,57,.94), rgba(12,25,42,.9));
        border:1px solid var(--line); border-radius:18px; padding:18px 19px;
        min-height:112px; box-shadow:0 10px 35px rgba(0,0,0,.08);
    }
    .metric-label { color:#91a4bf; font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
    .metric-value { font-family:'Space Grotesk',sans-serif; font-size:27px; font-weight:700; margin-top:8px; color:#f1f7ff; }
    .metric-foot { color:#7188a6; font-size:11px; margin-top:3px; }
    .section-label { color:#91a4bf; font-size:11px; text-transform:uppercase; letter-spacing:.16em; font-weight:700; margin:20px 0 10px; }
    .feature-card {
        background:rgba(13,26,43,.82); border:1px solid var(--line); border-radius:16px;
        padding:18px; height:100%;
    }
    .feature-icon { font-size:21px; margin-bottom:12px; }
    .feature-title { font-weight:700; color:#eaf2ff; font-size:14px; margin-bottom:6px; }
    .feature-copy { color:#91a4bf; font-size:12px; line-height:1.6; }
    .tiny-note { color:#7188a6; font-size:11px; line-height:1.6; }
    .chat-bubble-note {
        border:1px solid var(--line); border-radius:14px; padding:12px 14px;
        background:rgba(17,34,57,.55); color:#b7c7dc; font-size:13px;
    }
    div[data-testid="stChatMessage"] {
        border:1px solid rgba(148,176,210,.12);
        background:rgba(13,26,43,.62);
        border-radius:17px; padding:14px 16px; margin-bottom:12px;
    }
    div[data-testid="stChatInput"] {
        border:1px solid rgba(69,224,193,.27); border-radius:18px;
        background:#0d1a2b; box-shadow:0 8px 36px rgba(0,0,0,.22);
    }
    div[data-testid="stChatInput"] textarea { color:#eaf2ff !important; }
    /* Make Streamlit's native send control easy to spot */
    [data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, #45e0c1, #7bc8ff) !important;
        border: 0 !important;
        border-radius: 11px !important;
        color: #06151b !important;
        min-width: 42px !important;
        min-height: 38px !important;
        transition: transform .15s ease, filter .15s ease;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
        filter: brightness(1.08);
        transform: translateY(-1px);
    }
    [data-testid="stChatInputSubmitButton"] svg {
        stroke: #06151b !important;
    }
    .stButton > button {
        border:1px solid rgba(148,176,210,.18); border-radius:12px;
        background:rgba(17,34,57,.75); color:#d9e7f8; transition:all .18s ease;
        min-height:42px; font-weight:600;
    }
    .stButton > button:hover {
        border-color:rgba(69,224,193,.65); color:#a7f4e4;
        background:rgba(69,224,193,.08);
    }
    div[data-testid="stExpander"] {
        border:1px solid var(--line); border-radius:13px; background:rgba(13,26,43,.45);
    }
    hr { border-color:var(--line); }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Engine ----------
@st.cache_resource(show_spinner=False)
def load_engine():
    return GeminiQueryEngine()


@st.cache_resource(show_spinner=False)
def load_investigation_engine():
    """Load cleaned datasets for deterministic, evidence-backed investigations."""
    data = SupplyScopeData()
    data.load_all()
    data.clean_all()
    return SupplyScopeInvestigationEngine(data.get_datasets())


@st.cache_resource(show_spinner=False)
def load_root_cause_engine():
    """Load the same cleaned datasets for root-cause comparisons."""
    data = SupplyScopeData()
    data.load_all()
    data.clean_all()
    return SupplyScopeRootCauseEngine(data.get_datasets())


@st.cache_resource(show_spinner=False)
def load_document_qa_engine():
    """Load and index local documents for grounded document question answering."""
    engine = SupplyScopeDocumentQAEngine()
    engine.index_documents()
    return engine


@st.cache_resource(show_spinner=False)
def load_guard():
    """One guard shared by every visitor."""
    return DemoGuard()


def ask_with_guard(kind, question, is_opening_question, ask):
    """Reuse opening answers and apply demo limits. Returns (response, notice)."""
    guard = load_guard()
    if is_opening_question:
        saved = guard.cached(kind, question)
        if saved is not None:
            return saved, None
    notice = guard.check(question, st.session_state.questions_used)
    if notice:
        return None, notice
    st.session_state.questions_used += 1
    response = ask()
    if is_opening_question:
        guard.remember(kind, question, response)
    return response, None


# ---------- State ----------
if "questions_used" not in st.session_state:
    st.session_state.questions_used = 0
if "messages" not in st.session_state:
    st.session_state.messages = []
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []
if "engine_error" not in st.session_state:
    st.session_state.engine_error = None

DATASETS = [
    ("Orders", "20,000 records", "🧾"),
    ("Products", "25 records", "📦"),
    ("Suppliers", "10 records", "🏭"),
    ("Inventory", "25 records", "🗃️"),
    ("Shipments", "20,000 records", "🚚"),
    ("Warehouses", "5 records", "🏢"),
    ("Regions", "5 records", "🌐"),
    ("Demand Forecast", "300 records", "📈"),
]

SUGGESTIONS = [
    ("Revenue intelligence", "Which region generates the highest revenue, and how much does it contribute?"),
    ("Supplier risk", "Which suppliers have the most unfulfilled orders?"),
    ("Inventory health", "Which products are below their reorder point across warehouses?"),
    ("Delivery performance", "Compare delivery performance by transport mode."),
]


def render_result_preview(result):
    """Render useful tabular results without assuming one specific result shape."""
    if isinstance(result, pd.DataFrame):
        if not result.empty:
            st.dataframe(result, use_container_width=True, hide_index=True)
        return

    if isinstance(result, dict):
        # Some executor results wrap the actual rows in a DataFrame/list.
        for key in ("table", "data", "rows", "result", "results"):
            value = result.get(key)
            if isinstance(value, pd.DataFrame):
                if not value.empty:
                    st.dataframe(value, use_container_width=True, hide_index=True)
                return
            if isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
                st.dataframe(pd.DataFrame(value), use_container_width=True, hide_index=True)
                return

        # If result is already a row-oriented list stored in the dictionary.
        if result and all(isinstance(v, dict) for v in result.values()):
            try:
                st.dataframe(pd.DataFrame(result).T, use_container_width=True)
            except Exception:
                pass


def pretty_result(result):
    try:
        if isinstance(result, pd.DataFrame):
            return result.to_dict(orient="records")
        return result
    except Exception:
        return str(result)


def is_document_receiving_question(question: str) -> bool:
    """Route questions about the synthetic receiving workbook to Document QA."""
    q = (question or "").lower()
    demo_po_ids = ("po-1001", "po-1002", "po-1003", "po-1004", "po-1005", "po-1006", "po-1007", "po-1008")
    # Only suppliers that exist solely in the demo workbook. The others are also in
    # Suppliers.csv, so questions about them belong to the analytics engine.
    demo_suppliers = ("northstar packaging",)
    document_terms = (
        "receiving record", "receiving spreadsheet", "sample spreadsheet",
        "expected quantity", "received quantity", "short receipt",
        "shortage", "over-receipt", "over receipt", "damaged packaging",
        "discrepancy", "purchase orders are associated with", "supplier scorecard",
        "inbound po", "asn", "grn",
    )
    return (
        any(po in q for po in demo_po_ids)
        or any(supplier in q for supplier in demo_suppliers)
        # Whole words only, so "asn" does not match "hasn't" or "wasn't".
        or any(re.search(rf"\b{re.escape(term)}s?\b", q) for term in document_terms)
    )


def submit_question(question):
    question = (question or "").strip()
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})

    try:
        # The demo receiving records live in the uploaded Excel workbook, not in
        # the operational CSV datasets. Route these questions to Document QA even
        # if the user accidentally leaves the workspace selector on Chat.
        if is_document_receiving_question(question):
            with st.spinner("Searching uploaded receiving documents…"):
                document_engine = load_document_qa_engine()
                document_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                    if m.get("mode") == "document" or m.get("role") == "user"
                ][-10:]
                response, notice = ask_with_guard(
                    "document", question, len(st.session_state.messages) == 1,
                    lambda: document_engine.answer(question, history=document_history),
                )
            if notice:
                st.session_state.messages.append({"role": "assistant", "content": notice})
                return

            st.session_state.messages.append({
                "role": "assistant",
                "content": response.get("answer", "I couldn't find a supported answer in the uploaded documents."),
                "result": {},
                "plan": {},
                "question": question,
                "sources": response.get("sources", []),
                "evidence": response.get("evidence", []),
                "mode": "document",
                "timestamp": datetime.now().strftime("%H:%M"),
            })
            st.session_state.engine_error = None
            return

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-10:]
        ]

        # Give immediate feedback while Gemini plans, Pandas analyses,
        # and the response is generated.
        with st.spinner("SUPPLYSCOPE is analysing your question…"):
            engine = load_engine()
            response, notice = ask_with_guard(
                "chat", question, len(st.session_state.messages) == 1,
                lambda: engine.ask(
                    question,
                    conversation_history=history,
                    analysis_history=st.session_state.analysis_history,
                ),
            )
        if notice:
            st.session_state.messages.append({"role": "assistant", "content": notice})
            return

        answer = response.get(
            "answer",
            "I couldn't generate a response for that question."
        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "result": response.get("result", {}),
            "plan": response.get("plan", {}),
            "question": response.get("question", question),
            "timestamp": datetime.now().strftime("%H:%M"),
        })

        # Store analytical context for follow-up questions.
        plan = response.get("plan", {})
        result = response.get("result", {})
        if plan and result is not None:
            st.session_state.analysis_history.append({
                "question": response.get("question", question),
                "plan": plan,
                "result": pretty_result(result),
            })
            st.session_state.analysis_history = st.session_state.analysis_history[-4:]

        st.session_state.engine_error = None

    except Exception as exc:
        st.session_state.messages.append({
            "role": "assistant",
            "content": friendly_error(exc),
            "error": str(exc),
            "traceback": traceback.format_exc() if debug_enabled() else None,
            "question": question,
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        st.session_state.engine_error = str(exc)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">⌘</div>
            <div>
                <div class="brand-name">SUPPLYSCOPE</div>
                <div class="brand-sub">Supply chain intelligence</div>
            </div>
        </div>
        <div class="status-pill"><span class="status-dot"></span> ANALYTICS WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
    workspace_mode = st.radio(
        "Workspace mode",
        ["Chat", "Document QA", "Investigation Mode", "Root Cause Analysis"],
        index=0,
        help="Chat answers dataset questions. Document QA answers from uploaded files. Investigation and Root Cause modes run evidence-based Pandas analyses.",
    )
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.analysis_history = []
        st.session_state.engine_error = None
        st.rerun()

    st.markdown('<div class="section-label">Connected data</div>', unsafe_allow_html=True)
    for name, count, icon in DATASETS:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;padding:9px 2px;border-bottom:1px solid rgba(148,176,210,.08)">
                <div style="width:30px;height:30px;border-radius:9px;background:rgba(105,169,255,.09);display:flex;align-items:center;justify-content:center">{icon}</div>
                <div style="flex:1">
                    <div style="font-size:12px;color:#d9e7f8;font-weight:600">{name}</div>
                    <div style="font-size:10px;color:#7188a6">{count}</div>
                </div>
                <div style="width:6px;height:6px;border-radius:50%;background:#45e0c1"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-label">What you can explore</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tiny-note">
        • Revenue and order trends<br>
        • Supplier reliability and risk<br>
        • Inventory and reorder gaps<br>
        • Shipping and delivery performance<br>
        • Product and regional comparisons<br>
        • Demand forecasts and stock gaps<br>
        • Follow-up questions in context
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<div class="tiny-note">SUPPLYSCOPE Intelligence<br>Natural language · Python analytics · Multi-dataset context</div>',
        unsafe_allow_html=True,
    )


# ---------- Document QA ----------
if workspace_mode == "Document QA":
    st.markdown('<div class="eyebrow">DOCUMENT-GROUNDED ANSWERS</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Your documents. <span>Answers with evidence.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Ask questions about uploaded Word, PDF, text and Excel files. Answers are grounded in retrieved passages, with source filenames shown for verification. The sample documents currently in the project are synthetic demonstration materials.</div>',
        unsafe_allow_html=True,
    )

    if "document_messages" not in st.session_state:
        st.session_state.document_messages = []

    try:
        with st.spinner("Indexing uploaded documents…"):
            document_engine = load_document_qa_engine()

        st.success(f"Document search is ready. Indexed {len(document_engine.searcher.segments):,} searchable passages.")

        if not st.session_state.document_messages:
            st.markdown('<div class="section-label">Try a document question</div>', unsafe_allow_html=True)
            document_examples = [
                "Which purchase orders have short receipts? Include expected, received and shortage quantities.",
                "Which purchase order has damaged packaging, and what action is recommended?",
                "What steps are described for inbound PO, ASN and GRN processing?",
                "According to the supplier scorecard guide, what factors should be considered when evaluating a supplier?",
            ]
            example_cols = st.columns(2)
            for index, example in enumerate(document_examples):
                with example_cols[index % 2]:
                    if st.button(example, key=f"document_example_{index}", use_container_width=True):
                        st.session_state.document_pending_question = example
                        st.rerun()

        for index, message in enumerate(st.session_state.document_messages):
            with st.chat_message(message["role"], avatar="📄" if message["role"] == "assistant" else "👤"):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    st.caption("Sources: " + " · ".join(message["sources"]))
                if message["role"] == "assistant" and message.get("evidence"):
                    with st.expander("Inspect retrieved evidence", expanded=False):
                        for item in message["evidence"]:
                            st.markdown(f"**{item.get('source', 'Unknown source')}**")
                            st.write(item.get("text", ""))

        pending_question = st.session_state.pop("document_pending_question", None)
        document_prompt = st.chat_input(
            "Ask about purchase orders, receiving, supplier scorecards…",
            key="document_qa_chat_input",
        )
        question = document_prompt or pending_question

        if question and question.strip():
            question = question.strip()
            # Capture prior turns BEFORE appending the current question so the
            # engine can resolve follow-ups such as "What was its quantity?".
            document_history = [dict(message) for message in st.session_state.document_messages]
            st.session_state.document_messages.append({"role": "user", "content": question})
            with st.spinner("Searching documents and preparing an evidence-based answer…"):
                try:
                    result, notice = ask_with_guard(
                        "document", question, not document_history,
                        lambda: document_engine.answer(question, history=document_history),
                    )
                except Exception as exc:
                    traceback.print_exc()
                    result, notice = None, friendly_error(exc)
                if notice:
                    result = {"answer": notice}
            st.session_state.document_messages.append({
                "role": "assistant",
                "content": result.get("answer", "No answer was generated."),
                "sources": result.get("sources", []),
                "evidence": result.get("evidence", []),
            })
            st.rerun()

        st.caption("Document QA searches local files in Documents/uploaded. It does not change your analytics datasets or their calculations.")

    except Exception as exc:
        st.error("Document QA could not start.")
        traceback.print_exc()
        if debug_enabled():
            st.exception(exc)

    st.stop()


# ---------- Root Cause Analysis ----------
if workspace_mode == "Root Cause Analysis":
    st.markdown('<div class="eyebrow">EVIDENCE-BASED ROOT CAUSE REVIEW</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Root cause <span>analysis.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Compare unfulfilled-order rates across regions, suppliers and warehouses, plus delivery exceptions by transport mode. Rates are calculated from the full loaded datasets, not from a pre-filtered subset.</div>',
        unsafe_allow_html=True,
    )
    try:
        with st.spinner("Checking order outcomes and operational drivers…"):
            root_cause_engine = load_root_cause_engine()
            report = root_cause_engine.run_analysis()

        st.markdown('<div class="section-label">Analysis status</div>', unsafe_allow_html=True)
        st.info(report.get("summary", "Analysis completed."))

        findings = report.get("findings", [])
        if findings:
            st.markdown('<div class="section-label">Key findings</div>', unsafe_allow_html=True)
            for finding in findings:
                with st.container(border=True):
                    st.write(finding)

        recommendations = report.get("recommendations", [])
        if recommendations:
            st.markdown('<div class="section-label">Recommended checks</div>', unsafe_allow_html=True)
            for recommendation in recommendations:
                st.write(f"• {recommendation}")

        evidence = report.get("evidence", {})
        if evidence:
            st.markdown('<div class="section-label">Evidence tables</div>', unsafe_allow_html=True)
            tabs = st.tabs([name.replace("_", " ").title() for name in evidence.keys()])
            for tab, (table_name, table) in zip(tabs, evidence.items()):
                with tab:
                    if isinstance(table, pd.DataFrame) and not table.empty:
                        st.dataframe(table, use_container_width=True, hide_index=True)
                        st.download_button(
                            label=f"Download {table_name.replace('_', ' ').title()} CSV",
                            data=table.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"supplyScope_{table_name}.csv",
                            mime="text/csv",
                            key=f"root_cause_download_{table_name}",
                        )
                    else:
                        st.warning("No evidence rows were produced for this comparison.")

        errors = report.get("errors", [])
        if errors:
            st.markdown('<div class="section-label">Data quality warnings</div>', unsafe_allow_html=True)
            for error in errors:
                st.warning(error)

        methodology = report.get("methodology", [])
        if methodology:
            with st.expander("Methodology and definitions"):
                for item in methodology:
                    st.write(f"• {item}")

    except Exception as exc:
        st.error("Root Cause Analysis could not complete.")
        traceback.print_exc()
        if debug_enabled():
            st.exception(exc)
    st.stop()


# ---------- Investigation Mode ----------
if workspace_mode == "Investigation Mode":
    st.markdown('<div class="eyebrow">EVIDENCE-BASED OPERATIONS REVIEW</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Supply chain <span>investigation.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Run a consistent operational health check across fulfillment, suppliers, inventory, shipments and demand forecasts. Findings are calculated with Pandas from the connected datasets.</div>',
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Running cross-dataset investigation…"):
            investigation_engine = load_investigation_engine()
            report = investigation_engine.run_full_investigation()

        summary = report.get("summary", {})
        st.markdown('<div class="section-label">Executive summary</div>', unsafe_allow_html=True)
        if isinstance(summary, dict):
            metric_items = [
                ("TOTAL ORDERS", f"{summary.get('orders', 0):,}"),
                ("FULFILLED", f"{summary.get('fulfilled_orders', 0):,}"),
                ("DELAYED", f"{summary.get('delayed_orders', 0):,}"),
                ("PENDING", f"{summary.get('pending_orders', 0):,}"),
                ("UNFULFILLED", f"{summary.get('unfulfilled_orders', 0):,}"),
                ("UNFULFILLED RATE", f"{summary.get('unfulfilled_percent', 0):.2f}%"),
            ]
            metric_cols = st.columns(3)
            for index, (label, value) in enumerate(metric_items):
                with metric_cols[index % 3]:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.write(summary)

        findings = report.get("findings", [])
        if findings:
            st.markdown('<div class="section-label">Key findings</div>', unsafe_allow_html=True)
            for finding in findings:
                with st.container(border=True):
                    severity = finding.get("severity", "Info")
                    st.caption(f"Severity: {severity}")
                    st.markdown(f"**{finding.get('title', 'Finding')}**")
                    if finding.get("observation"):
                        st.write(finding["observation"])
                    if finding.get("interpretation"):
                        st.caption(f"Interpretation: {finding['interpretation']}")
                    if finding.get("evidence"):
                        with st.expander("Supporting metrics"):
                            metrics = finding["evidence"]
                            if isinstance(metrics, dict):
                                # Some engine payloads include an SVG placeholder or
                                # chart markup. Do not display that as a user-facing metric.
                                metrics = {
                                    key: value
                                    for key, value in metrics.items()
                                    if str(key).strip().lower() != "svg"
                                    and not (isinstance(value, str) and value.strip().lower() == "svg")
                                }

                            if isinstance(metrics, dict) and metrics:
                                metric_rows = []
                                for metric_name, metric_value in metrics.items():
                                    if isinstance(metric_value, (dict, list, tuple)):
                                        metric_value = json.dumps(metric_value, ensure_ascii=False, default=str)
                                    metric_rows.append({"Metric": str(metric_name).replace("_", " ").title(), "Value": metric_value})
                                st.dataframe(
                                    pd.DataFrame(metric_rows),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                            elif isinstance(metrics, (list, tuple)) and metrics:
                                st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)
                            elif metrics not in (None, {}, [], ""):
                                st.write(metrics)
                            else:
                                st.caption("No additional supporting metrics available.")

        recommendations = report.get("recommendations", [])
        if recommendations:
            st.markdown('<div class="section-label">Recommended actions</div>', unsafe_allow_html=True)
            for item in recommendations:
                with st.container(border=True):
                    st.caption(f"Priority: {item.get('priority', 'P2')}")
                    st.markdown(f"**{item.get('action', 'Recommended action')}**")
                    if item.get("basis"):
                        st.write(f"Basis: {item['basis']}")

        evidence = report.get("evidence", {})
        if evidence:
            st.markdown(
                '<div class="section-label">Evidence tables</div>',
                unsafe_allow_html=True
            )

            tabs = st.tabs(list(evidence.keys()))

            for tab, (table_name, records) in zip(tabs, evidence.items()):
                with tab:
                    try:
                        # Handle evidence already stored as a DataFrame.
                        if isinstance(records, pd.DataFrame):
                            table = records.copy()

                        # Handle evidence stored as a list of dictionaries.
                        elif isinstance(records, list):
                            table = pd.DataFrame(records)

                        # Handle evidence stored as a dictionary.
                        elif isinstance(records, dict):
                            try:
                                table = pd.DataFrame(records)
                            except ValueError:
                                # Unequal-length columns are aligned by index.
                                # Missing positions become NaN.
                                table = pd.DataFrame({
                                    key: (
                                        pd.Series(value)
                                        if isinstance(
                                            value,
                                            (list, tuple, pd.Series)
                                        )
                                        else pd.Series([value])
                                    )
                                    for key, value in records.items()
                                })

                        else:
                            table = pd.DataFrame()
                    except Exception:
                        table = pd.DataFrame()

                    if table.empty:
                        st.info(
                            "No evidence rows were produced "
                            "for this investigation check."
                        )
                    else:
                        st.dataframe(
                            table,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.download_button(
                            label=(
                                f"Download "
                                f"{table_name.replace('_', ' ').title()} CSV"
                            ),
                            data=table.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name=f"supplyScope_{table_name}.csv",
                            mime="text/csv",
                            key=f"download_{table_name}",
                        )

    except Exception as exc:
        st.error(
            "Investigation Mode could not complete. "
            "The Chat workspace remains available."
        )
        traceback.print_exc()
        if debug_enabled():
            st.exception(exc)

    st.stop()


# ---------- Main header ----------
left, right = st.columns([4, 1.2], vertical_alignment="center")
with left:
    st.markdown('<div class="eyebrow">INTELLIGENCE, CONNECTED</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">Your supply chain.<br><span>One conversation.</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-copy">Ask business questions in plain language. Explore orders, suppliers, inventory, shipments and forecasts together, then keep digging with contextual follow-ups.</div>',
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        """
        <div style="text-align:right;padding-top:10px">
            <div class="status-pill"><span class="status-dot"></span> SYSTEM READY</div>
            <div style="color:#7188a6;font-size:11px;margin-top:12px">ANALYTICS COPILOT · V1.0</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Lightweight product overview, visible when conversation is empty.
if not st.session_state.messages:
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("08", "CONNECTED DATASETS", "One connected supply-chain view"),
        ("40K+", "OPERATIONAL RECORDS", "Orders and shipment activity"),
        ("NATURAL", "LANGUAGE QUERIES", "Ask without writing code"),
        ("CONTEXT", "FOLLOW-UP READY", "Continue the line of analysis"),
    ]
    for col, (value, label, foot) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-label">Start with an insight</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for idx, (title, question) in enumerate(SUGGESTIONS):
        with cols[idx % 2]:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{"✦" if idx == 0 else "◈" if idx == 1 else "▦" if idx == 2 else "↗"}</div><div class="feature-title">{title}</div><div class="feature-copy">{question}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button("Explore this →", key=f"suggestion_{idx}", use_container_width=True):
                submit_question(question)
                st.rerun()

# ---------- Conversation ----------
if st.session_state.messages:
    st.markdown('<div class="section-label">Conversation</div>', unsafe_allow_html=True)

for index, message in enumerate(st.session_state.messages):
    role = message["role"]
    avatar = ("📄" if message.get("mode") == "document" else "🧭") if role == "assistant" else "👤"
    with st.chat_message(role, avatar=avatar):
        st.markdown(message["content"])
        if role == "assistant" and message.get("sources"):
            st.caption("Sources: " + " · ".join(message["sources"]))
        if role == "assistant" and message.get("evidence"):
            with st.expander("Inspect retrieved evidence", expanded=False):
                for item in message["evidence"]:
                    st.markdown(f"**{item.get('source', 'Unknown source')}**")
                    st.write(item.get("text", ""))
        if role == "assistant" and message.get("result") not in (None, {}, [], ""):
            with st.expander("Explore result details", expanded=False):
                render_result_preview(message["result"])
        if message.get("traceback"):
            with st.expander("Technical details", expanded=False):
                st.code(message["traceback"], language="text")

# ---------- Composer ----------
st.markdown(
    '<div class="tiny-note" style="margin:4px 0 8px 4px">Questions go to Google Gemini, so please don\'t type private information. '
    f'{load_guard().session_limit} AI questions per visit.</div>',
    unsafe_allow_html=True,
)
prompt = st.chat_input("Ask about revenue, suppliers, inventory, shipments, forecasts…")
if prompt:
    submit_question(prompt)
    st.rerun()

if st.session_state.engine_error and debug_enabled():
    st.warning("The last request returned an error. Open the technical details under that response to inspect it.")

st.markdown(
    """
    <div style="position:fixed;bottom:0;left:0;right:0;pointer-events:none;height:55px;background:linear-gradient(180deg,transparent,rgba(8,17,31,.95));z-index:1"></div>
    """,
    unsafe_allow_html=True,
)
