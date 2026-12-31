import os
import re
import hashlib
import ipaddress
from urllib.parse import urlparse, unquote

import numpy as np
import streamlit as st
import requests
from pypdf import PdfReader
from email_validator import validate_email, EmailNotValidError
from sentence_transformers import SentenceTransformer
import faiss

try:
    from groq import Groq
except ImportError:
    Groq = None


# ---------------------------------------------------------------------
# Page setup and visual design
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="CyberShield AI | Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 12% 0%, rgba(0,190,255,.12), transparent 28%),
          radial-gradient(circle at 90% 10%, rgba(0,255,170,.08), transparent 25%),
          #07111f;
        color: #e8f2ff;
    }
    [data-testid="stSidebar"] { background: #091827; border-right: 1px solid #16334a; }
    .hero {
        padding: 26px 28px; border: 1px solid #17415b; border-radius: 20px;
        background: linear-gradient(120deg, rgba(10,39,61,.96), rgba(7,25,42,.88));
        box-shadow: 0 12px 40px rgba(0,0,0,.18); margin-bottom: 22px;
    }
    .hero h1 { margin: 0; color: #f2f8ff; font-size: 2.15rem; font-weight: 800; }
    .hero p { color: #9dbbd0; margin: 8px 0 0; }
    .eyebrow { color: #39d9ff; letter-spacing: 2px; font-size: .75rem; font-weight: 800; }
    .metric {
        background: linear-gradient(145deg,#10283b,#0b1c2c); border: 1px solid #1b4057;
        border-radius: 15px; padding: 17px; min-height: 105px;
    }
    .metric-label { color: #91afc4; font-size: .82rem; }
    .metric-value { color: #f1f8ff; font-size: 1.8rem; font-weight: 800; margin-top: 5px; }
    .panel {
        background: rgba(11,29,45,.88); border: 1px solid #1a3a50;
        border-radius: 16px; padding: 18px; margin-bottom: 14px;
    }
    .muted { color: #9db5c7; }
    div.stButton > button {
        background: linear-gradient(90deg,#00aeea,#00c99a); color: #041522;
        border: 0; border-radius: 10px; font-weight: 800; min-height: 44px;
    }
    div.stButton > button:hover { color: #00131e; border: 0; filter: brightness(1.08); }
    [data-testid="stMetric"] { background: #10283b; border: 1px solid #1b4057; padding: 12px; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Configuration and session state
# ---------------------------------------------------------------------
def get_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return os.getenv(name, default)


GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_KNOWLEDGE = [
    "Phishing is a social engineering technique that attempts to trick people into revealing credentials, one-time passwords, payment details, or other sensitive information.",
    "Urgent requests, threats of account closure, unexpected prizes, unusual payment instructions, and requests to bypass normal procedures can be phishing indicators.",
    "A sender display name is not proof of identity. Compare the actual sender address with the reply-to address and verify unexpected requests through a trusted independent channel.",
    "Do not open unexpected attachments or follow suspicious links. Navigate to a service using a known official address instead of a link in an unsolicited message.",
    "A valid email address format does not prove that the mailbox exists, that the sender is authentic, or that the message is safe.",
    "A familiar brand name in a URL does not prove that the destination is official. Inspect the actual hostname and registered domain, not just words appearing elsewhere in the URL.",
    "HTTPS encrypts a connection but does not prove that a website is legitimate or trustworthy.",
    "Never share passwords, one-time passwords, recovery codes, or payment credentials in response to an unsolicited message.",
    "Treat risk scores as decision-support indicators, not guarantees. A low score does not establish that a URL or message is safe.",
]


for key, default in {
    "scans": 0,
    "threats": 0,
    "safe_results": 0,
    "history": [],
    "kb_chunks": [],
    "kb_sources": [],
    "faiss_index": None,
    "embedder": None,
    "kb_hashes": set(),
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------
SUSPICIOUS_TLDS = {
    "zip", "mov", "click", "top", "work", "country", "gq", "tk", "ml", "cf"
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly", "shorturl.at",
    "rb.gy", "ow.ly", "buff.ly"
}
BRANDS = {
    "paypal": ["paypal.com"],
    "microsoft": ["microsoft.com", "live.com", "office.com"],
    "google": ["google.com", "gmail.com"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.co.uk"],
    "facebook": ["facebook.com", "fb.com"],
    "instagram": ["instagram.com"],
    "whatsapp": ["whatsapp.com"],
    "netflix": ["netflix.com"],
    "linkedin": ["linkedin.com"],
}
RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def add_history(kind, target, level, score, summary):
    st.session_state.scans += 1
    if level in ("HIGH", "CRITICAL"):
        st.session_state.threats += 1
    elif level == "LOW":
        st.session_state.safe_results += 1
    st.session_state.history.insert(
        0,
        {
            "type": kind,
            "target": str(target)[:90],
            "risk": level,
            "score": score,
            "summary": summary[:180],
        },
    )
    st.session_state.history = st.session_state.history[:30]


def risk_level(score):
    if score >= 75:
        return "CRITICAL"
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text, chunk_size=850, overlap=140):
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_urls(text):
    pattern = r"""(?i)\b(?:https?://|www\.)[^\s<>"'()\[\]{}]+"""
    found = re.findall(pattern, text or "")
    cleaned = []
    for item in found:
        item = item.rstrip(".,;:!?")
        if item not in cleaned:
            cleaned.append(item)
    return cleaned


def normalize_url(raw_url):
    raw_url = (raw_url or "").strip()
    if not raw_url:
        raise ValueError("Please enter a URL.")
    if raw_url.lower().startswith("www."):
        raw_url = "https://" + raw_url
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_url):
        raw_url = "https://" + raw_url
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a valid HTTP or HTTPS URL.")
    return raw_url, parsed


def analyze_url(raw_url):
    findings = []
    score = 0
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
        findings.append(("MEDIUM", f"The top-level domain .{tld} is sometimes associated with abusive links; this alone is not proof."))
        score += 12

    decoded = unquote(normalized).lower()
    keywords = ["login", "verify", "password", "secure", "account", "update", "wallet", "payment", "otp"]
    hits = [word for word in keywords if word in decoded]
    if hits:
        findings.append(("MEDIUM", "The URL contains sensitive-action wording: " + ", ".join(hits[:6]) + "."))
        score += min(20, 5 * len(hits))

    for brand, official_domains in BRANDS.items():
        if brand in host and not any(host == d or host.endswith("." + d) for d in official_domains):
            findings.append(("HIGH", f"The hostname contains '{brand}' but does not match the listed official domain patterns."))
            score += 35
            break

    if not findings:
        findings.append(("INFO", "No configured high-risk URL patterns were detected. This is not proof that the destination is safe."))

    score = min(score, 100)
    level = risk_level(score)
    return {
        "input": raw_url,
        "normalized": normalized,
        "hostname": host,
        "score": score,
        "risk": level,
        "findings": findings,
        "recommendation": (
            "Do not open the link. Verify the sender and destination through a trusted independent channel."
            if level in ("HIGH", "CRITICAL")
            else "Check the destination independently and avoid entering credentials or payment details unless verified."
            if level == "MEDIUM"
            else "No configured warning pattern was found. Continue to verify the destination before trusting it."
        ),
    }


def validate_address(address):
    try:
        result = validate_email(address.strip(), check_deliverability=False)
        return True, result.normalized, "Email syntax is valid. Mailbox existence and sender authenticity are not verified."
    except EmailNotValidError as exc:
        return False, address.strip(), str(exc)


def analyze_email(sender, reply_to, subject, body, attachment_name=""):
    findings = []
    score = 0
    valid, normalized_sender, sender_note = validate_address(sender)
    if not valid:
        findings.append(("HIGH", f"Sender email format is invalid: {sender_note}"))
        score += 35

    if reply_to.strip():
        reply_valid, normalized_reply, reply_note = validate_address(reply_to)
        if not reply_valid:
            findings.append(("MEDIUM", f"Reply-to format is invalid: {reply_note}"))
            score += 15
        elif valid:
            sender_domain = normalized_sender.split("@")[-1].lower()
            reply_domain = normalized_reply.split("@")[-1].lower()
            if sender_domain != reply_domain:
                findings.append(("HIGH", f"Sender and reply-to domains differ ({sender_domain} vs {reply_domain})."))
                score += 30

    combined = f"{subject}\n{body}".lower()
    urgency_terms = ["urgent", "immediately", "act now", "suspended", "limited time", "within 24 hours", "final warning"]
    credential_terms = ["password", "one-time password", "otp", "verification code", "login details", "recovery code"]
    payment_terms = ["payment", "bank transfer", "wire transfer", "invoice", "gift card", "bitcoin", "crypto", "refund"]
    urgency_hits = [x for x in urgency_terms if x in combined]
    credential_hits = [x for x in credential_terms if x in combined]
    payment_hits = [x for x in payment_terms if x in combined]

    if urgency_hits:
        findings.append(("MEDIUM", "Urgency or pressure wording detected: " + ", ".join(urgency_hits[:5]) + "."))
        score += min(20, len(urgency_hits) * 6)
    if credential_hits:
        findings.append(("HIGH", "The message refers to passwords, OTPs, or verification credentials: " + ", ".join(credential_hits[:5]) + "."))
        score += min(30, len(credential_hits) * 10)
    if payment_hits:
        findings.append(("HIGH", "The message contains payment or financial-action wording: " + ", ".join(payment_hits[:5]) + "."))
        score += min(25, len(payment_hits) * 7)

    urls = extract_urls(body)
    url_results = []
    for item in urls:
        try:
            result = analyze_url(item)
            url_results.append(result)
            if result["risk"] in ("HIGH", "CRITICAL"):
                findings.append(("HIGH", f"Suspicious URL indicator in email: {item} ({result['risk']}, score {result['score']})."))
                score += 15
            elif result["risk"] == "MEDIUM":
                findings.append(("MEDIUM", f"URL requires caution: {item} (score {result['score']})."))
                score += 7
        except ValueError:
            findings.append(("MEDIUM", f"Could not validate an extracted link: {item}"))
            score += 5

    if attachment_name.strip():
        findings.append(("INFO", f"Attachment supplied for review: {attachment_name}. The file itself has not been opened or scanned."))
    if not findings:
        findings.append(("INFO", "No configured phishing indicators were detected in the supplied text."))

    score = min(score, 100)
    level = risk_level(score)
    return {
        "sender": normalized_sender,
        "reply_to": reply_to.strip() or "Not supplied",
        "subject": subject,
        "score": score,
        "risk": level,
        "findings": findings,
        "urls": url_results,
        "recommendation": (
            "Do not reply, click links, open attachments, or share credentials. Verify the request using a known trusted contact method."
            if level in ("HIGH", "CRITICAL")
            else "Treat the message cautiously. Verify the sender and any request independently before taking action."
            if level == "MEDIUM"
            else "No configured warning pattern was found. This does not authenticate the sender or prove the message is safe."
        ),
        "syntax_note": sender_note,
    }


# ---------------------------------------------------------------------
# Advanced RAG: Sentence Transformers + normalized FAISS vectors
# ---------------------------------------------------------------------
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
    vectors = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    st.session_state.faiss_index = index
    st.session_state.kb_chunks = list(chunks)
    st.session_state.kb_sources = list(sources or ["Knowledge base"] * len(chunks))


def retrieve_context(query, top_k=4, threshold=0.25):
    index = st.session_state.faiss_index
    chunks = st.session_state.kb_chunks
    if index is None or not chunks:
        return []
    model = load_embedder()
    vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    k = min(max(1, int(top_k)), len(chunks))
    scores, indices = index.search(vector, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0 and float(score) >= threshold:
            results.append({
                "text": chunks[int(idx)],
                "source": st.session_state.kb_sources[int(idx)],
                "score": float(score),
            })
    return results


def ingest_pdfs(uploaded_files):
    all_chunks, all_sources = [], []
    duplicates, accepted = [], []
    for uploaded in uploaded_files:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest in st.session_state.kb_hashes:
            duplicates.append(uploaded.name)
            continue
        try:
            import io
            reader = PdfReader(io.BytesIO(data))
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            extracted = clean_text("\n".join(pages))
            if not extracted:
                st.warning(f"No selectable text found in {uploaded.name}. It may be a scanned PDF requiring OCR.")
                continue
            pieces = chunk_text(extracted)
            all_chunks.extend(pieces)
            all_sources.extend([uploaded.name] * len(pieces))
            st.session_state.kb_hashes.add(digest)
            accepted.append((uploaded.name, len(pieces)))
        except Exception as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")

    if all_chunks:
        combined_chunks = st.session_state.kb_chunks + all_chunks
        combined_sources = st.session_state.kb_sources + all_sources
        rebuild_faiss_index(combined_chunks, combined_sources)
    return accepted, duplicates


# ---------------------------------------------------------------------
# LLM: evidence-grounded response, with deterministic fallback
# ---------------------------------------------------------------------
def llm_security_analysis(task, evidence, user_content):
    if not GROQ_API_KEY or Groq is None:
        return None, "Groq is not configured; showing rule-based findings and retrieved evidence only."
    system_prompt = """
You are CyberShield AI, a defensive cybersecurity analysis assistant.
Stay strictly within cybersecurity, phishing, email safety, URL safety and defensive guidance.
Use the supplied observations and retrieved knowledge as evidence.
Separate observed indicators from assumptions. Never claim a URL or email is safe merely because
no indicator was found. Do not invent scans, reputation checks, mailbox verification, or evidence.
Give concise sections: Assessment, Evidence, Limitations, Recommended safe action.
If evidence is insufficient, say so clearly.
"""
    evidence_text = "\n\n".join(
        [f"[{i+1}] Source: {item['source']} | similarity: {item['score']:.3f}\n{item['text']}"
         for i, item in enumerate(evidence)]
    ) or "No matching uploaded knowledge-base passages were retrieved."
    prompt = f"Task: {task}\n\nObserved analysis:\n{user_content}\n\nRetrieved knowledge:\n{evidence_text}"
    try:
        client = Groq(api_key=GROQ_API_KEY)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1100,
        )
        return completion.choices[0].message.content, None
    except Exception as exc:
        return None, f"AI explanation unavailable: {exc}. Rule-based findings are still shown."


def cybersecurity_scope_check(question):
    terms = [
        "cyber", "security", "phish", "scam", "email", "e-mail", "url", "link",
        "malware", "password", "otp", "account", "privacy", "fraud", "hacked",
        "breach", "domain", "website", "social media", "safe", "threat",
    ]
    return any(term in question.lower() for term in terms)


def show_report(report, title="Security Report"):
    st.markdown(f"### {title}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk level", report["risk"])
    c2.metric("Risk score", f'{report["score"]}/100')
    c3.metric("Indicators", sum(1 for item in report["findings"] if item[0] != "INFO"))
    if report["risk"] == "CRITICAL":
        st.error("CRITICAL RISK — severe warning indicators detected.")
    elif report["risk"] == "HIGH":
        st.error("HIGH RISK — strong warning indicators detected.")
    elif report["risk"] == "MEDIUM":
        st.warning("MEDIUM RISK — some suspicious signals require caution.")
    else:
        st.success("LOW RISK — limited configured indicators; this is not a safety guarantee.")

    with st.container(border=True):
        st.markdown("**Observed indicators**")
        for severity, finding in report["findings"]:
            if severity == "HIGH":
                st.markdown(f"- 🔴 **{severity}:** {finding}")
            elif severity == "MEDIUM":
                st.markdown(f"- 🟠 **{severity}:** {finding}")
            else:
                st.markdown(f"- ℹ️ **{severity}:** {finding}")
        st.markdown("**Recommended next action**")
        st.write(report["recommendation"])


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ CyberShield AI")
    st.caption("Advanced RAG-powered cybersecurity platform")
    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "URL & Social Link Analyzer",
            "Email Security Analyzer",
            "Knowledge Base (RAG)",
            "AI Security Assistant",
            "Scan History",
        ],
    )
    st.divider()
    st.markdown("**Hybrid AI Architecture**")
    st.caption("Rule Engine  +  Semantic RAG  +  LLM Analysis")
    if GROQ_API_KEY:
        st.success("Groq AI: configured")
    else:
        st.info("Groq AI: rule-based mode")
    st.caption("Embedding model: all-MiniLM-L6-v2")
    st.caption("Vector index: FAISS (cosine-style similarity)")


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">INTELLIGENT DETECTION • EVIDENCE-BASED ANALYSIS</div>
          <h1>🛡️ CyberShield AI</h1>
          <p>Detect threats • Analyze risks • Stay secure</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    metrics = [
        ("Total Security Scans", st.session_state.scans),
        ("Threats Detected", st.session_state.threats),
        ("Low-Risk Results", st.session_state.safe_results),
        ("Knowledge Chunks", len(st.session_state.kb_chunks)),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="metric"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown("### Security Activity Monitoring")
        if st.session_state.history:
            st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
        else:
            st.info("No scans yet. Start with the URL or Email Analyzer.")
    with right:
        st.markdown("### Detection Pipeline")
        steps = [
            "01  User input & validation",
            "02  Cybersecurity scope check",
            "03  Rule-based detection",
            "04  Text cleaning & chunking",
            "05  Semantic embeddings",
            "06  FAISS retrieval",
            "07  LLM analysis",
            "08  Evidence check & risk score",
            "09  Final security report",
        ]
        for step in steps:
            st.markdown(f"- {step}")
    st.markdown("### Quick start")
    st.write("Use the navigation menu to inspect a URL, analyze a suspicious email, or upload your cybersecurity PDF documents.")


# ---------------------------------------------------------------------
# URL and social media analyzer
# ---------------------------------------------------------------------
elif page == "URL & Social Link Analyzer":
    st.markdown("## 🔗 URL & Social Media Link Analyzer")
    st.caption("Inspect links from social platforms, search services, emails and websites.")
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
        st.markdown("**URL details**")
        st.write(f"Normalized URL: `{report['normalized']}`")
        st.write(f"Actual hostname: `{report['hostname']}`")
        st.caption("This app performs local pattern checks. It does not prove website ownership, inspect page content, or query a live threat-intelligence service.")


# ---------------------------------------------------------------------
# Email analyzer
# ---------------------------------------------------------------------
elif page == "Email Security Analyzer":
    st.markdown("## ✉️ Email Security Analyzer")
    st.caption("Check sender syntax, reply-to mismatch, phishing language, credential/payment requests and every extracted URL.")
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
        st.write(f"**Sender:** {report['sender']}")
        st.write(f"**Reply-to:** {report['reply_to']}")
        st.info(report["syntax_note"])
        if report["urls"]:
            st.markdown("**Extracted URL analysis**")
            for item in report["urls"]:
                with st.expander(f"{item['risk']} — {item['hostname']} (score {item['score']})"):
                    st.write(item["normalized"])
                    for severity, finding in item["findings"]:
                        st.write(f"- {severity}: {finding}")
        st.caption("Attachment names are recorded only. The attachment file is not uploaded, opened, sandboxed or malware-scanned.")


# ---------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------
elif page == "Knowledge Base (RAG)":
    st.markdown("## 📚 Advanced RAG Knowledge Base")
    st.write("Upload cybersecurity PDFs. Text is extracted, cleaned, split into overlapping chunks, embedded with Sentence Transformers and indexed in FAISS.")
    uploaded = st.file_uploader("Upload PDF knowledge documents", type=["pdf"], accept_multiple_files=True)
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Process PDFs", use_container_width=True, disabled=not uploaded):
            with st.spinner("Extracting, chunking, embedding and indexing PDFs..."):
                accepted, duplicates = ingest_pdfs(uploaded)
            if accepted:
                st.success("Processed: " + ", ".join(f"{name} ({count} chunks)" for name, count in accepted))
            if duplicates:
                st.info("Skipped duplicate files: " + ", ".join(duplicates))
            if not accepted and not duplicates:
                st.warning("No new PDF text was added.")
    with col2:
        if st.button("Load Built-in Cybersecurity Notes", use_container_width=True):
            combined = st.session_state.kb_chunks + DEFAULT_KNOWLEDGE
            sources = st.session_state.kb_sources + ["Built-in cybersecurity notes"] * len(DEFAULT_KNOWLEDGE)
            with st.spinner("Building semantic FAISS index..."):
                rebuild_faiss_index(combined, sources)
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
        st.info("Upload your PDF books and process them, or load the built-in notes to create the first FAISS index.")
    st.caption("Scanned/image-only PDFs may need OCR before text can be indexed. Duplicate detection uses the uploaded file's SHA-256 hash.")


# ---------------------------------------------------------------------
# AI Security Assistant
# ---------------------------------------------------------------------
elif page == "AI Security Assistant":
    st.markdown("## 🤖 AI Security Assistant")
    st.caption("Cybersecurity-only assistant. Answers are grounded in retrieved knowledge when available.")
    question = st.text_area("Ask a cybersecurity question", height=130, placeholder="Example: What warning signs should I check in a suspicious password-reset email?")
    top_k = st.slider("Retrieved passages (Top-K)", 1, 8, 4)
    threshold = st.slider("Minimum similarity threshold", 0.0, 0.8, 0.25, 0.05)
    if st.button("Ask CyberShield AI", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not cybersecurity_scope_check(question):
            st.warning("CyberShield AI is limited to cybersecurity topics. Please ask about phishing, email safety, URLs, scams, passwords or online threats.")
        else:
            with st.spinner("Searching the knowledge base and preparing an evidence-based response..."):
                evidence = retrieve_context(question, top_k=top_k, threshold=threshold)
                answer, warning = llm_security_analysis("Answer the user's cybersecurity question", evidence, question)
            st.session_state.last_assistant = {
                "question": question,
                "answer": answer,
                "warning": warning,
                "evidence": evidence,
            }
    result = st.session_state.get("last_assistant")
    if result:
        if result["answer"]:
            st.markdown("### AI Security Guidance")
            st.markdown(result["answer"])
        else:
            st.info("AI-generated explanation is not available. Retrieved evidence is shown below.")
        if result["warning"]:
            st.caption(result["warning"])
        st.markdown("### Retrieved Evidence")
        if result["evidence"]:
            for i, item in enumerate(result["evidence"], 1):
                with st.expander(f"Passage {i} — {item['source']} | relevance {item['score']:.3f}"):
                    st.write(item["text"])
        else:
            st.warning("No passage met the similarity threshold. Upload relevant cybersecurity PDFs or lower the threshold carefully.")
        st.caption("Do not treat an AI response or risk score as a guarantee of safety.")


# ---------------------------------------------------------------------
# Scan history
# ---------------------------------------------------------------------
elif page == "Scan History":
    st.markdown("## 🧾 Recent Scan History")
    if st.session_state.history:
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
        if st.button("Clear session history"):
            st.session_state.history = []
            st.session_state.scans = 0
            st.session_state.threats = 0
            st.session_state.safe_results = 0
            st.rerun()
    else:
        st.info("Your scan history will appear here during this app session.")


st.markdown("---")
st.caption(
    "CyberShield AI is a decision-support prototype. It does not perform a full malware scan, "
    "verify mailbox existence, authenticate senders, or guarantee that any URL or email is safe."
)
