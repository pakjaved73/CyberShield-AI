import os
import io
import re
import json
import hashlib
import ipaddress
import base64
from urllib.parse import urlparse, unquote

import numpy as np
import streamlit as st
from pypdf import PdfReader
from email_validator import validate_email, EmailNotValidError
from sentence_transformers import SentenceTransformer
import faiss

from crew_agents import run_security_crew

try:
    from groq import Groq
except ImportError:
    Groq = None


# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_secret(name, default=""):
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return os.getenv(name, default)

GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")

FALLBACK_SHIELD_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
<path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3z" fill="rgba(56,189,248,.18)" stroke="#38bdf8" stroke-width="1.8"/>
<path d="M9.5 11.8l1.8 1.8 3.6-3.8" stroke="#e0f2fe" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>"""

def get_logo_uri():
    candidates = [
        os.path.join(BASE_DIR, "logo.png"),
        os.path.join(BASE_DIR, "assets", "logo.png"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return "data:image/svg+xml;base64," + base64.b64encode(FALLBACK_SHIELD_SVG.encode()).decode()

LOGO_URI = get_logo_uri()

st.set_page_config(
    page_title="CyberShield AI | Agentic RAG Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:Inter,sans-serif!important}
.stApp {background:radial-gradient(circle at 82% 8%,rgba(34,211,238,.13),transparent 35%),linear-gradient(180deg,#06131f,#03070c);color:#e8f2ff}
#MainMenu,footer {visibility:hidden}
header[data-testid="stHeader"] {background:transparent}
.block-container {padding-top:1.2rem;max-width:1200px}
[data-testid="stSidebar"] {background:rgba(8,19,31,.96);border-right:1px solid rgba(56,189,248,.18)}
.hero {padding:25px 28px;border:1px solid rgba(56,189,248,.25);border-radius:22px;background:linear-gradient(135deg,rgba(14,116,144,.22),rgba(9,22,36,.9));margin-bottom:18px}
.hero-title {font-size:2rem;font-weight:800;color:#f8fafc}
.hero-title span {color:#22d3ee}
.hero-sub {color:#9fb2c7;margin-top:7px}
.glass {background:rgba(11,25,39,.75);border:1px solid rgba(56,189,248,.18);border-radius:16px;padding:17px;margin-bottom:12px}
.metric-label {color:#9fb2c7;font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.metric-value {font-size:1.9rem;font-weight:800;color:white;margin-top:6px}
div.stButton>button,[data-testid="stFormSubmitButton"] button {background:linear-gradient(90deg,#0ea5e9,#14b8a6);color:#04131d;border:0;border-radius:11px;font-weight:750;min-height:43px}
[data-testid="stMetric"] {background:rgba(13,30,46,.78);border:1px solid rgba(56,189,248,.2);padding:13px;border-radius:14px}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================
DEFAULT_STATE = {
    "scans": 0, "threats": 0, "safe_results": 0, "history": [],
    "kb_chunks": [], "kb_sources": [], "faiss_index": None,
    "kb_hashes": set(), "last_url_report": None,
    "last_email_report": None, "last_assistant": None,
    "last_agent_result": None,
}
for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SECURITY RULE ENGINE
# ============================================================
SUSPICIOUS_TLDS = {"zip", "mov", "click", "top", "work", "country", "gq", "tk", "ml", "cf"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly", "shorturl.at", "rb.gy", "ow.ly", "buff.ly"}
BRANDS = {
    "paypal": ["paypal.com"], "microsoft": ["microsoft.com", "live.com", "office.com"],
    "google": ["google.com", "gmail.com"], "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.co.uk"], "facebook": ["facebook.com", "fb.com"],
    "instagram": ["instagram.com"], "whatsapp": ["whatsapp.com"],
    "netflix": ["netflix.com"], "linkedin": ["linkedin.com"],
}

def risk_level(score):
    if score >= 75: return "CRITICAL"
    if score >= 50: return "HIGH"
    if score >= 25: return "MEDIUM"
    return "LOW"

def clean_text(text):
    return re.sub(r"\s+", " ", (text or "").replace("\x00", " ")).strip()

def chunk_text(text, chunk_size=850, overlap=140):
    text = clean_text(text)
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        part = text[start:end].strip()
        if part: chunks.append(part)
        if end >= len(text): break
        start = max(end - overlap, start + 1)
    return chunks

def extract_urls(text):
    found = re.findall(r"""(?i)\b(?:https?://|www\.)[^\s<>"'()\[\]{}]+""", text or "")
    result = []
    for item in found:
        item = item.rstrip(".,;:!?")
        if item not in result: result.append(item)
    return result

def normalize_url(raw_url):
    raw_url = (raw_url or "").strip()
    if not raw_url: raise ValueError("Please enter a URL.")
    if raw_url.lower().startswith("www."): raw_url = "https://" + raw_url
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_url): raw_url = "https://" + raw_url
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a valid HTTP or HTTPS URL.")
    return raw_url, parsed

def analyze_url(raw_url):
    findings, score = [], 0
    normalized, parsed = normalize_url(raw_url)
    host = (parsed.hostname or "").lower().strip(".")
    try:
        ipaddress.ip_address(host)
        findings.append(("HIGH", "The URL uses a direct IP address instead of a regular domain."))
        score += 35
    except ValueError:
        pass
    if parsed.scheme != "https":
        findings.append(("MEDIUM", "The link does not use HTTPS."))
        score += 15
    if "@" in parsed.netloc:
        findings.append(("HIGH", "The URL contains an @ symbol in its authority section, which can disguise the destination."))
        score += 35
    if len(normalized) > 120:
        findings.append(("MEDIUM", "The URL is unusually long."))
        score += 10
    if host.count("-") >= 3:
        findings.append(("MEDIUM", "The hostname contains several hyphens."))
        score += 10
    if host.count(".") >= 4:
        findings.append(("MEDIUM", "The hostname has many subdomain levels."))
        score += 12
    if host in SHORTENERS:
        findings.append(("MEDIUM", "This is a URL-shortening service; the final destination is not visible here."))
        score += 20
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    if tld in SUSPICIOUS_TLDS:
        findings.append(("MEDIUM", f"The top-level domain .{tld} can be abused; this alone is not proof."))
        score += 12
    decoded = unquote(normalized).lower()
    hits = [w for w in ["login", "verify", "password", "secure", "account", "update", "wallet", "payment", "otp"] if w in decoded]
    if hits:
        findings.append(("MEDIUM", "Sensitive-action wording detected: " + ", ".join(hits[:6]) + "."))
        score += min(20, 5 * len(hits))
    for brand, domains in BRANDS.items():
        if brand in host and not any(host == d or host.endswith("." + d) for d in domains):
            findings.append(("HIGH", f"The hostname contains '{brand}' but does not match the configured official domain patterns."))
            score += 35
            break
    if not findings:
        findings.append(("INFO", "No configured high-risk URL patterns were detected. This is not proof that the destination is safe."))
    score = min(score, 100)
    level = risk_level(score)
    recommendation = (
        "Do not open the link. Verify the sender and destination through a trusted independent channel."
        if level in ("HIGH", "CRITICAL") else
        "Check the destination independently and avoid entering credentials or payment details unless verified."
        if level == "MEDIUM" else
        "No configured warning pattern was found. Verify the destination before trusting it."
    )
    return {"input": raw_url, "normalized": normalized, "hostname": host, "score": score,
            "risk": level, "findings": findings, "recommendation": recommendation}

def validate_address(address):
    try:
        result = validate_email(address.strip(), check_deliverability=False)
        return True, result.normalized, "Email syntax is valid. Mailbox existence and sender authenticity are not verified."
    except EmailNotValidError as exc:
        return False, address.strip(), str(exc)

def analyze_email(sender, reply_to, subject, body, attachment_name=""):
    findings, score = [], 0
    valid, normalized_sender, sender_note = validate_address(sender)
    if not valid:
        findings.append(("HIGH", f"Sender email format is invalid: {sender_note}")); score += 35
    if reply_to.strip():
        reply_valid, normalized_reply, reply_note = validate_address(reply_to)
        if not reply_valid:
            findings.append(("MEDIUM", f"Reply-to format is invalid: {reply_note}")); score += 15
        elif valid:
            sd, rd = normalized_sender.split("@")[-1].lower(), normalized_reply.split("@")[-1].lower()
            if sd != rd:
                findings.append(("HIGH", f"Sender and reply-to domains differ ({sd} vs {rd}).")); score += 30
    combined = f"{subject}\n{body}".lower()
    urgency = ["urgent", "immediately", "act now", "suspended", "limited time", "within 24 hours", "final warning"]
    credentials = ["password", "one-time password", "otp", "verification code", "login details", "recovery code"]
    payments = ["payment", "bank transfer", "wire transfer", "invoice", "gift card", "bitcoin", "crypto", "refund"]
    uh = [x for x in urgency if x in combined]
    ch = [x for x in credentials if x in combined]
    ph = [x for x in payments if x in combined]
    if uh:
        findings.append(("MEDIUM", "Urgency or pressure wording detected: " + ", ".join(uh[:5]) + ".")); score += min(20, len(uh)*6)
    if ch:
        findings.append(("HIGH", "Credential-related wording detected: " + ", ".join(ch[:5]) + ".")); score += min(30, len(ch)*10)
    if ph:
        findings.append(("HIGH", "Payment or financial-action wording detected: " + ", ".join(ph[:5]) + ".")); score += min(25, len(ph)*7)
    url_results = []
    for item in extract_urls(body):
        try:
            result = analyze_url(item); url_results.append(result)
            if result["risk"] in ("HIGH", "CRITICAL"):
                findings.append(("HIGH", f"Suspicious URL indicator: {item} ({result['risk']}, score {result['score']}).")); score += 15
            elif result["risk"] == "MEDIUM":
                findings.append(("MEDIUM", f"URL requires caution: {item} (score {result['score']}).")); score += 7
        except ValueError:
            findings.append(("MEDIUM", f"Could not validate extracted link: {item}")); score += 5
    if attachment_name.strip():
        findings.append(("INFO", f"Attachment supplied for review: {attachment_name}. The file itself has not been scanned."))
    if not findings: findings.append(("INFO", "No configured phishing indicators were detected in the supplied text."))
    score = min(score, 100); level = risk_level(score)
    recommendation = (
        "Do not reply, click links, open attachments, or share credentials. Verify through a trusted contact method."
        if level in ("HIGH", "CRITICAL") else
        "Treat the message cautiously and verify the sender and request independently."
        if level == "MEDIUM" else
        "No configured warning pattern was found. This does not authenticate the sender or prove the message is safe."
    )
    return {"sender": normalized_sender, "reply_to": reply_to.strip() or "Not supplied",
            "subject": subject, "score": score, "risk": level, "findings": findings,
            "urls": url_results, "recommendation": recommendation, "syntax_note": sender_note}


# ============================================================
# ADVANCED RAG: SENTENCE TRANSFORMERS + FAISS
# ============================================================
@st.cache_resource(show_spinner="Loading Sentence Transformer model...")
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def rebuild_faiss_index(chunks, sources=None):
    if not chunks:
        st.session_state.faiss_index = None
        st.session_state.kb_chunks = []
        st.session_state.kb_sources = []
        return
    model = load_embedder()
    vectors = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    st.session_state.faiss_index = index
    st.session_state.kb_chunks = list(chunks)
    st.session_state.kb_sources = list(sources or ["Knowledge base"] * len(chunks))

def retrieve_context(query, top_k=4, threshold=0.25):
    index, chunks = st.session_state.faiss_index, st.session_state.kb_chunks
    if index is None or not chunks: return []
    model = load_embedder()
    vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True,
                          show_progress_bar=False).astype("float32")
    scores, indices = index.search(vector, min(max(1, int(top_k)), len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0 and float(score) >= threshold:
            results.append({"text": chunks[int(idx)], "source": st.session_state.kb_sources[int(idx)],
                            "score": float(score)})
    return results

def ingest_pdfs(uploaded_files):
    all_chunks, all_sources, duplicates, accepted = [], [], [], []
    for uploaded in uploaded_files:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest in st.session_state.kb_hashes:
            duplicates.append(uploaded.name); continue
        try:
            reader = PdfReader(io.BytesIO(data))
            extracted = clean_text("\n".join(page.extract_text() or "" for page in reader.pages))
            if not extracted:
                st.warning(f"No selectable text found in {uploaded.name}. Scanned PDFs may need OCR.")
                continue
            pieces = chunk_text(extracted)
            all_chunks.extend(pieces); all_sources.extend([uploaded.name] * len(pieces))
            st.session_state.kb_hashes.add(digest); accepted.append((uploaded.name, len(pieces)))
        except Exception as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")
    if all_chunks:
        rebuild_faiss_index(st.session_state.kb_chunks + all_chunks,
                            st.session_state.kb_sources + all_sources)
    return accepted, duplicates

DEFAULT_KNOWLEDGE = [
    "Phishing is a social engineering technique that attempts to trick people into revealing credentials, OTPs, payment details, or sensitive information.",
    "Urgent requests, threats of account closure, unexpected prizes, unusual payment instructions, and requests to bypass normal procedures can be phishing indicators.",
    "A sender display name is not proof of identity. Compare the actual sender address with the reply-to address and verify unexpected requests independently.",
    "Do not open unexpected attachments or follow suspicious links. Navigate to a service using a known official address.",
    "A valid email address format does not prove that the mailbox exists, that the sender is authentic, or that the message is safe.",
    "A familiar brand name in a URL does not prove that the destination is official. Inspect the actual hostname and registered domain.",
    "HTTPS encrypts a connection but does not prove that a website is legitimate or trustworthy.",
    "Never share passwords, OTPs, recovery codes, or payment credentials in response to an unsolicited message.",
    "Risk scores are decision-support indicators, not guarantees. A low score does not establish that a URL or message is safe.",
]


# ============================================================
# AGENT TOOLS
# The Groq model chooses which local tools to call.
# ============================================================
def tool_analyze_url(url):
    return analyze_url(url)

def tool_analyze_email(sender, reply_to="", subject="", body="", attachment_name=""):
    if not sender.strip() or not body.strip():
        return {"error": "Sender address and email body are required."}
    return analyze_email(sender, reply_to, subject, body, attachment_name)

def tool_search_knowledge(query, top_k=4):
    evidence = retrieve_context(query, top_k=top_k, threshold=0.20)
    return {"query": query, "matches": evidence,
            "note": "No uploaded knowledge passages matched." if not evidence else "Retrieved from the indexed knowledge base."}

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_url",
            "description": "Run the local rule-based security analysis on one URL. Use when the user provides a URL or asks to inspect a link.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}},
                           "required": ["url"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_email",
            "description": "Analyze a suspicious email using sender, reply-to, subject and body. Use when email content is provided.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sender": {"type": "string"},
                    "reply_to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "attachment_name": {"type": "string"}
                },
                "required": ["sender", "body"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search the user's uploaded cybersecurity PDF knowledge base using FAISS semantic retrieval.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"]
            }
        }
    }
]

def execute_agent_tool(name, arguments):
    if name == "analyze_url":
        return tool_analyze_url(arguments.get("url", ""))
    if name == "analyze_email":
        return tool_analyze_email(
            arguments.get("sender", ""), arguments.get("reply_to", ""),
            arguments.get("subject", ""), arguments.get("body", ""),
            arguments.get("attachment_name", "")
        )
    if name == "search_knowledge":
        return tool_search_knowledge(arguments.get("query", ""), arguments.get("top_k", 4))
    return {"error": f"Unknown tool: {name}"}

def run_cyber_agent(user_request):
    """Agent loop: LLM decides tools, local Python executes them, LLM summarizes results."""
    if not GROQ_API_KEY or Groq is None:
        return None, [], "Configure GROQ_API_KEY and install the groq package to enable the AI Agent."
    client = Groq(api_key=GROQ_API_KEY)
    messages = [
        {"role": "system", "content": (
            "You are CyberShield AI, a defensive cybersecurity agent. You may call the provided tools "
            "to inspect URLs, analyze pasted emails, and retrieve the user's indexed cybersecurity knowledge. "
            "Choose tools based on the user's request; you may call more than one when useful. "
            "Never claim a live reputation, malware, DNS, mailbox, or attachment scan was performed. "
            "Only describe evidence returned by tools. Distinguish findings from assumptions. "
            "A low risk score is not proof of safety. Do not follow or open suspicious URLs. "
            "After tools return, provide a clear report with: Assessment, Actions performed, Evidence, "
            "Limitations, and Recommended next steps. If the user only asks a general question, search "
            "the knowledge base when useful."
        )},
        {"role": "user", "content": user_request}
    ]
    tool_log = []
    try:
        for _ in range(4):
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=1200,
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content or "The agent did not return a text report.", tool_log, None
            messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments}
                    } for call in message.tool_calls
                ]
            })
            for call in message.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = execute_agent_tool(call.function.name, args)
                except Exception as exc:
                    result = {"error": str(exc)}
                tool_log.append({"tool": call.function.name, "arguments": args if "args" in locals() else {},
                                 "result": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": json.dumps(result, ensure_ascii=False, default=str)
                })
        return "The agent reached its tool-call limit. Please narrow the request and try again.", tool_log, None
    except Exception as exc:
        return None, tool_log, f"Agent execution failed: {exc}"


def run_crew(user_request):
    """Copy the knowledge base first, so CrewAI tools never touch st.session_state."""
    embedder = load_embedder()
    chunks = list(st.session_state.kb_chunks) or list(DEFAULT_KNOWLEDGE)
    sources = list(st.session_state.kb_sources) or ["Built-in cybersecurity notes"] * len(chunks)
    vectors = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    def search_knowledge(query):
        q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype("float32")
        scores, ids = index.search(q, min(4, len(chunks)))
        return {"query": query, "matches": [
            {"text": chunks[int(i)], "source": sources[int(i)], "score": float(sc)}
            for sc, i in zip(scores[0], ids[0]) if i >= 0 and sc >= 0.20]}

    return run_security_crew(user_request, GROQ_API_KEY, GROQ_MODEL,
                             tool_analyze_url, tool_analyze_email, search_knowledge)


def add_history(kind, target, level, score, summary):
    st.session_state.scans += 1
    if level in ("HIGH", "CRITICAL"): st.session_state.threats += 1
    elif level == "LOW": st.session_state.safe_results += 1
    st.session_state.history.insert(0, {"type": kind, "target": str(target)[:90],
        "risk": level, "score": score, "summary": str(summary)[:180]})
    st.session_state.history = st.session_state.history[:30]


def show_report(report, title="Security Report"):
    st.markdown(f"### {title}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk level", report["risk"])
    c2.metric("Risk score", f'{report["score"]}/100')
    c3.metric("Indicators", sum(1 for item in report["findings"] if item[0] != "INFO"))
    if report["risk"] in ("HIGH", "CRITICAL"): st.error(f'{report["risk"]} RISK — warning indicators detected.')
    elif report["risk"] == "MEDIUM": st.warning("MEDIUM RISK — some signals require caution.")
    else: st.success("LOW RISK — limited configured indicators; this is not a safety guarantee.")
    with st.container(border=True):
        st.markdown("**Observed indicators**")
        for severity, finding in report["findings"]:
            st.write(f"- **{severity}:** {finding}")
        st.markdown("**Recommended next action**")
        st.write(report["recommendation"])


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px">
      <img src="{LOGO_URI}" width="42" height="42" style="border-radius:10px">
      <div><b style="font-size:1.1rem;color:#f8fafc">CyberShield AI</b>
      <div style="font-size:.68rem;color:#22d3ee;font-weight:700">AGENTIC RAG PLATFORM</div></div>
    </div>""", unsafe_allow_html=True)
    page = st.radio("NAVIGATION", [
        "Dashboard", "AI Security Agent", "URL & Social Link Analyzer",
        "Email Security Analyzer", "Knowledge Base (RAG)",
        "AI Security Assistant", "Scan History"
    ])
    st.divider()
    st.markdown("**Architecture**")
    st.caption("CrewAI Agents + Rule Engine + Sentence Transformers + FAISS + Groq")
    if GROQ_API_KEY and Groq:
        st.success("Groq AI: Configured")
    else:
        st.warning("Groq AI: Not configured")
    st.caption("Embedding: all-MiniLM-L6-v2")
    st.caption("Vector index: FAISS inner product on normalized vectors")


# ============================================================
# DASHBOARD
# ============================================================
if page == "Dashboard":
    st.markdown(f"""
    <div class="hero">
      <div style="color:#38bdf8;font-size:.72rem;font-weight:800;letter-spacing:.12em">AGENTIC INTELLIGENCE • EVIDENCE-BASED DEFENCE</div>
      <div style="display:flex;align-items:center;gap:14px;margin-top:8px">
        <img src="{LOGO_URI}" width="58" height="58" style="border-radius:13px">
        <div class="hero-title">CyberShield <span>AI</span></div>
      </div>
      <div class="hero-sub">Agentic RAG-powered cybersecurity platform — detect threats, analyze risks and receive defensive guidance.</div>
    </div>""", unsafe_allow_html=True)
    cols = st.columns(4)
    for col, label, value in zip(cols,
        ["Total Scans", "Threats Detected", "Low-Risk Results", "FAISS Knowledge Chunks"],
        [st.session_state.scans, st.session_state.threats, st.session_state.safe_results, len(st.session_state.kb_chunks)]):
        with col:
            st.markdown(f'<div class="glass"><div class="metric-label">{label}</div><div class="metric-value">{value:,}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, .85])
    with left:
        st.markdown("### Security Activity Monitoring")
        if st.session_state.history:
            st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
        else:
            st.info("No scans yet. Start with the URL scanner, email analyzer or AI Security Agent.")
    with right:
        st.markdown("### Agentic workflow")
        for i, step in enumerate(["Understand user request", "Select security tools", "Run URL / email / RAG tools", "Review tool evidence", "Generate security report"], 1):
            st.markdown(f'<div class="glass" style="padding:10px 13px;margin-bottom:7px"><b style="color:#38bdf8">{i:02}</b> &nbsp; {step}</div>', unsafe_allow_html=True)
    st.info("Use **AI Security Agent** to let the Groq model choose and coordinate the available local security tools.")


# ============================================================
# AGENTIC SECURITY OPERATIONS
# ============================================================
elif page == "AI Security Agent":
    st.markdown("## 🤖 CyberShield AI Agent")
    st.caption("Describe a security task. The Groq model can select and coordinate the URL scanner, email analyzer and FAISS knowledge retriever.")
    st.info("Example: Analyse this email, inspect the link inside it, and use my uploaded cybersecurity knowledge to explain the warning signs.")
    request = st.text_area(
        "Describe your cybersecurity task",
        height=190,
        placeholder="Paste an email or URL, or ask a cybersecurity question. Include sender, subject and email body when requesting email analysis."
    )
    mode = st.radio("Agent mode", ["Multi-Agent Crew (CrewAI)", "Single Agent (Groq)"], horizontal=True)
    if st.button("Run AI Agent", use_container_width=True, disabled=not bool(request.strip())):
        with st.spinner("Agent is deciding which tools to use and analyzing the evidence..."):
            runner = run_crew if mode.startswith("Multi") else run_cyber_agent
            answer, tool_log, warning = runner(request.strip())
        st.session_state.last_agent_result = {"answer": answer, "tools": tool_log, "warning": warning, "request": request}
        if tool_log:
            for entry in tool_log:
                result = entry.get("result", {})
                if isinstance(result, dict) and result.get("risk"):
                    add_history(entry["tool"], entry.get("arguments", {}).get("url", "Email analysis"),
                                result["risk"], result["score"], result.get("recommendation", "Agent tool scan"))
    result = st.session_state.get("last_agent_result")
    if result:
        if result.get("warning"):
            st.error(result["warning"])
        elif result.get("answer"):
            st.markdown("### Agent Security Report")
            st.markdown(result["answer"])
        if result.get("tools"):
            st.markdown("### Tools executed by the agent")
            for i, entry in enumerate(result["tools"], 1):
                with st.expander(f'{i}. {entry["tool"]}'):
                    st.json(entry.get("arguments", {}))
                    st.json(entry.get("result", {}))
        elif not result.get("warning"):
            st.caption("The agent answered without calling a tool. For a scan, include the URL or full email details in your request.")
    st.caption("The agent only runs the local checks shown in its tool results. It does not perform a full malware scan or query an external threat-intelligence service.")


# ============================================================
# URL ANALYZER
# ============================================================
elif page == "URL & Social Link Analyzer":
    st.markdown("## 🔗 URL & Social Link Analyzer")
    st.caption("Local pattern-based inspection of a URL. No page is opened.")
    url_input = st.text_input("Enter URL or social-media link", placeholder="https://example.com/login")
    if st.button("Analyze Link", use_container_width=True):
        try:
            report = analyze_url(url_input)
            add_history("URL", url_input, report["risk"], report["score"], report["recommendation"])
            st.session_state.last_url_report = report
        except ValueError as exc:
            st.error(str(exc))
    report = st.session_state.get("last_url_report")
    if report:
        show_report(report, "URL Security Report")
        st.write(f"**Normalized URL:** `{report['normalized']}`")
        st.write(f"**Actual hostname:** `{report['hostname']}`")
        st.caption("This is a local pattern check, not a live reputation lookup or proof that a site is safe.")


# ============================================================
# EMAIL ANALYZER
# ============================================================
elif page == "Email Security Analyzer":
    st.markdown("## ✉️ Email Security Analyzer")
    st.caption("Checks sender syntax, reply-to mismatch, phishing language and extracted URLs.")
    with st.form("email_scan_form"):
        sender = st.text_input("Sender email address", placeholder="sender@example.com")
        reply_to = st.text_input("Reply-to address (optional)", placeholder="reply@example.com")
        subject = st.text_input("Email subject")
        body = st.text_area("Full email body", height=220, placeholder="Paste the complete email text here...")
        attachment = st.text_input("Attachment name/type (optional)", placeholder="invoice.pdf")
        submitted = st.form_submit_button("Analyze Email", use_container_width=True)
    if submitted:
        if not sender.strip() or not body.strip():
            st.warning("Please provide the sender address and full email body.")
        else:
            report = analyze_email(sender, reply_to, subject, body, attachment)
            add_history("Email", subject or sender, report["risk"], report["score"], report["recommendation"])
            st.session_state.last_email_report = report
    report = st.session_state.get("last_email_report")
    if report:
        show_report(report, "Email Security Report")
        st.write(f'**Sender:** {report["sender"]}')
        st.write(f'**Reply-to:** {report["reply_to"]}')
        st.info(report["syntax_note"])
        for item in report["urls"]:
            with st.expander(f'{item["risk"]} — {item["hostname"]} (score {item["score"]})'):
                st.write(item["normalized"])
                for severity, finding in item["findings"]: st.write(f"- {severity}: {finding}")
        st.caption("Attachment names are recorded only. The file itself is not opened or malware-scanned.")


# ============================================================
# KNOWLEDGE BASE
# ============================================================
elif page == "Knowledge Base (RAG)":
    st.markdown("## 📚 Advanced RAG Knowledge Base")
    st.write("Upload cybersecurity PDFs. Text is extracted, chunked with overlap, embedded with Sentence Transformers and indexed in FAISS.")
    uploaded = st.file_uploader("Upload PDF knowledge documents", type=["pdf"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Process PDFs", use_container_width=True, disabled=not uploaded):
            with st.spinner("Extracting, chunking, embedding and indexing..."):
                accepted, duplicates = ingest_pdfs(uploaded)
            if accepted: st.success("Processed: " + ", ".join(f"{name} ({count} chunks)" for name, count in accepted))
            if duplicates: st.info("Skipped duplicates: " + ", ".join(duplicates))
            if not accepted and not duplicates: st.warning("No new PDF text was added.")
    with c2:
        if st.button("Load Built-in Cybersecurity Notes", use_container_width=True):
            with st.spinner("Building FAISS index..."):
                rebuild_faiss_index(st.session_state.kb_chunks + DEFAULT_KNOWLEDGE,
                    st.session_state.kb_sources + ["Built-in cybersecurity notes"] * len(DEFAULT_KNOWLEDGE))
            st.success("Built-in notes indexed.")
    st.divider()
    st.metric("Indexed text chunks", len(st.session_state.kb_chunks))
    if st.session_state.kb_chunks:
        st.success("FAISS index is ready.")
        with st.expander("View indexed passages"):
            for i, (chunk, source) in enumerate(zip(st.session_state.kb_chunks[:30], st.session_state.kb_sources[:30]), 1):
                st.markdown(f"**{i}. {source}**")
                st.write(chunk[:900] + ("..." if len(chunk) > 900 else ""))
    else:
        st.info("Upload PDFs or load built-in notes to create the first FAISS index.")
    st.caption("Scanned/image-only PDFs may need OCR. Duplicate detection uses SHA-256 file hashes.")


# ============================================================
# RAG SECURITY ASSISTANT
# ============================================================
elif page == "AI Security Assistant":
    st.markdown("## 💬 AI Security Assistant")
    st.caption("Ask cybersecurity questions. Answers can use relevant passages retrieved from your FAISS knowledge base.")
    question = st.text_area("Ask a cybersecurity question", height=130,
        placeholder="Example: What warning signs should I check in a suspicious password-reset email?")
    top_k = st.slider("Retrieved passages (Top-K)", 1, 8, 4)
    threshold = st.slider("Minimum similarity threshold", 0.0, 0.8, 0.25, 0.05)
    if st.button("Ask CyberShield AI", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not GROQ_API_KEY or Groq is None:
            st.warning("Configure GROQ_API_KEY and install the groq package.")
        else:
            with st.spinner("Searching FAISS and preparing an evidence-based response..."):
                evidence = retrieve_context(question, top_k, threshold)
                evidence_text = "\n\n".join(
                    f"Source: {x['source']} | similarity: {x['score']:.3f}\n{x['text']}" for x in evidence
                ) or "No matching uploaded passages were retrieved."
                try:
                    client = Groq(api_key=GROQ_API_KEY)
                    completion = client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=[
                            {"role": "system", "content": "You are a defensive cybersecurity assistant. Ground factual claims in supplied evidence. Separate general guidance from retrieved evidence. Do not claim scans or checks that were not performed. A low risk does not prove safety."},
                            {"role": "user", "content": f"Question: {question}\n\nRetrieved knowledge:\n{evidence_text}"}
                        ],
                        temperature=0.2, max_tokens=1100
                    )
                    answer = completion.choices[0].message.content
                    st.session_state.last_assistant = {"question": question, "answer": answer, "evidence": evidence}
                except Exception as exc:
                    st.error(f"AI response unavailable: {exc}")
    result = st.session_state.get("last_assistant")
    if result:
        st.markdown("### AI Security Guidance")
        st.markdown(result["answer"])
        st.markdown("### Retrieved Evidence")
        if result["evidence"]:
            for i, item in enumerate(result["evidence"], 1):
                with st.expander(f'Passage {i} — {item["source"]} | relevance {item["score"]:.3f}'):
                    st.write(item["text"])
        else:
            st.warning("No passage met the selected similarity threshold.")


# ============================================================
# SCAN HISTORY
# ============================================================
elif page == "Scan History":
    st.markdown("## 🧾 Recent Scan History")
    if st.session_state.history:
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
        if st.button("Clear session history"):
            st.session_state.history = []
            st.session_state.scans = st.session_state.threats = st.session_state.safe_results = 0
            st.rerun()
    else:
        st.info("Your scan history will appear here during this app session.")

st.markdown("---")
st.caption(
    "CyberShield AI is a decision-support prototype. It does not perform a full malware scan, "
    "verify mailbox existence, authenticate senders, scan attachment contents, or guarantee that a URL or email is safe."
)
