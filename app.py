
import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import io
import math
import hashlib
from pathlib import Path
from urllib.parse import urlparse
from collections import Counter
from datetime import datetime

from pypdf import PdfReader

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    RAG_AVAILABLE = True
except Exception:
    RAG_AVAILABLE = False

try:
    from groq import Groq
except Exception:
    Groq = None


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_NAME = "CyberShield AI"
MODEL_NAME = "openai/gpt-oss-120b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 40

DANGEROUS_EXTENSIONS = [
    ".exe", ".scr", ".bat", ".cmd", ".apk", ".msi",
    ".ps1", ".vbs", ".js"
]

SHORTENERS = [
    "bit.ly", "tinyurl.com", "t.co",
    "is.gd", "cutt.ly", "rb.gy"
]

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "password",
    "banking", "secure", "update", "free",
    "winner", "gift", "confirm", "wallet",
    "signin", "payment"
]


# =====================================================
# SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "rag_store" not in st.session_state:
    st.session_state.rag_store = None

if "chat" not in st.session_state:
    st.session_state.chat = []


# =====================================================
# DESIGN / CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #07111f, #0b1728);
    color: #e5f1ff;
}

[data-testid="stSidebar"] {
    background: #0b1728;
    border-right: 1px solid #173b50;
}

.hero {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(120deg, #102d48, #103c43);
    border: 1px solid #176b7d;
    margin-bottom: 25px;
}

.hero h1 {
    color: #22d3ee;
    font-size: 32px;
    margin-bottom: 5px;
}

.hero p {
    color: #b7d5e9;
}

.metric {
    background: rgba(16, 48, 70, 0.8);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #17546b;
    text-align: center;
}

.metric h2 {
    color: #22d3ee;
    font-size: 30px;
}

.metric p {
    color: #b7d5e9;
}

.stButton button {
    background: linear-gradient(90deg, #06b6d4, #10b981);
    color: #07111f;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 42px;
}

.stButton button p {
    color: #07111f;
}

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background-color: #102238;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# API KEY
# =====================================================

def get_api_key():

    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def get_client(key):

    if not key or Groq is None:
        return None

    return Groq(api_key=key)


# =====================================================
# GROQ AI
# =====================================================

def ask_ai(key, prompt, system=None):

    client = get_client(key)

    if client is None:
        return "Please configure your Groq API key in Streamlit Secrets."

    response = client.chat.completions.create(
        model=st.session_state.get("groq_model", MODEL_NAME),
        messages=[
            {
                "role": "system",
                "content": system or (
                    "You are CyberShield AI, a professional "
                    "cybersecurity assistant. Explain threats, "
                    "phishing, malware, URLs and security concepts. "
                    "Give defensive and educational guidance. "
                    "Do not claim that a URL is verified safe "
                    "without reliable threat intelligence."
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=2000
    )

    return response.choices[0].message.content or ""


# =====================================================
# URL THREAT SCANNER
# =====================================================

def scan_url(url):

    url = url.strip()
    score = 0
    reasons = []

    if not url:
        return 0, ["Please enter a URL."], "Invalid"

    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url

    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""

        if not host or "." not in host:
            return 0, ["Invalid URL or hostname."], "Invalid"

        if parsed.scheme != "https":
            score += 15
            reasons.append("URL does not use HTTPS.")

        if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host):
            score += 25
            reasons.append("URL uses an IP address instead of a domain.")

        if "@" in url:
            score += 25
            reasons.append("URL contains an @ symbol.")

        if len(url) > 100:
            score += 10
            reasons.append("Unusually long URL.")

        if host.count("-") >= 3:
            score += 10
            reasons.append("Domain contains multiple hyphens.")

        if len(host.split(".")) > 4:
            score += 10
            reasons.append("Unusually deep subdomain structure.")

        if any(word in url.lower() for word in SUSPICIOUS_WORDS):
            score += 15
            reasons.append("Contains words commonly used in phishing links.")

        if any(shortener in host.lower() for shortener in SHORTENERS):
            score += 20
            reasons.append("URL uses a known link-shortening service.")

        if any(url.lower().split("?")[0].endswith(ext)
               for ext in DANGEROUS_EXTENSIONS):
            score += 25
            reasons.append("URL points to a potentially risky file extension.")

        if not reasons:
            reasons.append("No obvious suspicious URL patterns detected.")

        score = min(score, 100)

        if score >= 60:
            status = "High Risk"
        elif score >= 30:
            status = "Medium Risk"
        else:
            status = "Low Risk"

        return score, reasons, status

    except Exception:
        return 0, ["Unable to analyse this URL."], "Invalid"


# =====================================================
# PDF / TXT DOCUMENT READER
# =====================================================

def extract_document(file):

    name = file.name.lower()

    try:

        if name.endswith(".pdf"):

            reader = PdfReader(io.BytesIO(file.getvalue()))

            text = ""

            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"

            return text

        elif name.endswith(".txt"):

            return file.getvalue().decode(
                "utf-8", errors="ignore"
            )

    except Exception as exc:
        st.error(f"Document error: {exc}")

    return ""


# =====================================================
# TEXT CHUNKING
# =====================================================

def create_chunks(text):

    words = text.split()

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):

        chunk = words[start:start + CHUNK_SIZE]

        if len(chunk) >= 8:
            chunks.append(" ".join(chunk))

        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


# =====================================================
# EMBEDDING MODEL
# =====================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():

    return SentenceTransformer(EMBED_MODEL)


# =====================================================
# BUILD FAISS INDEX
# =====================================================

def build_rag_index(documents):

    if not RAG_AVAILABLE:
        raise RuntimeError("FAISS or Sentence Transformers is unavailable.")

    all_chunks = []

    for document in documents:

        chunks = create_chunks(document["text"])

        for chunk in chunks:

            all_chunks.append({
                "name": document["name"],
                "text": chunk
            })

    if not all_chunks:
        raise ValueError("No readable text found in documents.")

    model = load_embedding_model()

    vectors = model.encode(
        [item["text"] for item in all_chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])

    index.add(vectors)

    return all_chunks, index


# =====================================================
# RAG SEARCH
# =====================================================

def search_documents(question, store, top_k=5):

    if not store:
        return []

    chunks, index = store

    model = load_embedding_model()

    query_vector = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    scores, ids = index.search(
        query_vector,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], ids[0]):

        if idx >= 0 and score >= 0.25:

            results.append({
                **chunks[int(idx)],
                "similarity": float(score)
            })

    return results


# =====================================================
# CYBERSECURITY AI ASSISTANT WITH RAG
# =====================================================

def security_answer(key, question, store):

    sources = search_documents(question, store)

    context = ""

    if sources:

        context = "\n\n".join(
            f"[Source {i+1}] {s['name']}\n{s['text']}"
            for i, s in enumerate(sources)
        )

    if context:

        prompt = f"""
        USER QUESTION:
        {question}

        RELEVANT SECURITY DOCUMENTS:
        {context}

        Instructions:
        1. Use the uploaded documents as your primary source.
        2. Clearly distinguish document information from general guidance.
        3. Do not invent facts or citations.
        4. Explain the answer in simple language.
        5. Include source names where applicable.
        """

    else:

        prompt = f"""
        Answer this cybersecurity question:

        {question}

        Provide educational and defensive guidance.
        No document evidence was retrieved.
        Do not pretend that an uploaded document supports the answer.
        """

    answer = ask_ai(key, prompt)

    return answer, sources


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ CyberShield AI</h1>
    <p>Advanced RAG Powered Intelligent Cybersecurity
    & Threat Detection Platform</p>
    <p>AI Security Assistant | URL Scanner | Threat Analysis</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🛡️ CyberShield AI")

    st.caption("Your Intelligent Security Guard")

    st.divider()

    menu = st.radio(
        "Navigation",
        [
            "Dashboard",
            "URL Threat Scanner",
            "AI Security Assistant",
            "Document Knowledge Base",
            "Scan History",
            "About"
        ]
    )

    st.divider()

    api_key = get_api_key()

    if not api_key:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Use Streamlit Secrets for deployment."
        )

    st.session_state.groq_model = MODEL_NAME

    if api_key:
        st.success("Groq API configured")
    else:
        st.warning("AI key not configured")


# =====================================================
# DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.title("📊 Security Dashboard")

    total = len(st.session_state.history)

    threats = sum(
        1 for item in st.session_state.history
        if item["status"] in ["High Risk", "Medium Risk"]
    )

    safe = sum(
        1 for item in st.session_state.history
        if item["status"] == "Low Risk"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f'<div class="metric"><h2>{total}</h2>'
            '<p>Total Scans</p></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="metric"><h2>{threats}</h2>'
            '<p>Threat Alerts</p></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f'<div class="metric"><h2>{safe}</h2>'
            '<p>Low-Risk URLs</p></div>',
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f'<div class="metric"><h2>{len(st.session_state.documents)}</h2>'
            '<p>Security Documents</p></div>',
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("🔐 Security Monitoring")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            df.tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No security scans available yet.")

    st.caption(
        "Note: URL scores are heuristic indicators, not verified "
        "malware or phishing verdicts."
    )


# =====================================================
# URL SCANNER
# =====================================================

elif menu == "URL Threat Scanner":

    st.title("🔍 URL Threat Scanner")

    st.write(
        "Analyse suspicious URLs using security indicators."
    )

    url = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("🛡️ Scan URL", use_container_width=True):

        if not url.strip():

            st.warning("Please enter a URL.")

        else:

            score, reasons, status = scan_url(url)

            if status == "Invalid":

                st.error("Invalid URL. Please enter a valid URL.")

            else:

                st.session_state.history.append({
                    "URL": url,
                    "Risk Score": score,
                    "status": status,
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M")
                })

                st.subheader("Scan Result")

                st.metric("Risk Score", f"{score}/100")

                if status == "High Risk":
                    st.error("🚨 HIGH RISK INDICATORS")

                elif status == "Medium Risk":
                    st.warning("⚠️ MEDIUM RISK INDICATORS")

                else:
                    st.success("🟢 LOW RISK INDICATORS")

                st.write("### Detection Details")

                for reason in reasons:
                    st.write(f"• {reason}")

                st.info(
                    "This is a preliminary URL-pattern analysis. "
                    "A low score does not prove that a website is safe. "
                    "No website was opened or contacted."
                )


# =====================================================
# AI SECURITY ASSISTANT
# =====================================================

elif menu == "AI Security Assistant":

    st.title("🤖 AI Security Assistant")

    st.write(
        "Ask questions about phishing, malware, "
        "network security and cyber threats."
    )

    for message in st.session_state.chat:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your cybersecurity question..."
    )

    if question:

        st.session_state.chat.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            if not api_key:

                answer = "Please configure your Groq API key first."

            else:

                try:

                    with st.spinner("CyberShield AI is analysing..."):

                        answer, sources = security_answer(
                            api_key,
                            question,
                            st.session_state.rag_store
                        )

                except Exception as exc:

                    answer = f"AI Error: {exc}"
                    sources = []

            st.markdown(answer)

            if sources:

                with st.expander("📚 Retrieved Documents"):

                    for source in sources:

                        st.markdown(
                            f"**{source['name']}** "
                            f"(Similarity: {source['similarity']:.2f})"
                        )

                        st.write(source["text"])

        st.session_state.chat.append({
            "role": "assistant",
            "content": answer
        })


# =====================================================
# DOCUMENT KNOWLEDGE BASE
# =====================================================

elif menu == "Document Knowledge Base":

    st.title("📚 Cybersecurity Knowledge Base")

    st.write(
        "Upload cybersecurity PDF or TXT documents "
        "to create your private RAG knowledge base."
    )

    if not RAG_AVAILABLE:

        st.error(
            "Install faiss-cpu and sentence-transformers "
            "to activate the RAG system."
        )

    uploaded_files = st.file_uploader(
        "Upload Security Documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("⚙️ Process Documents", use_container_width=True):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        elif not RAG_AVAILABLE:

            st.error("RAG dependencies are unavailable.")

        else:

            new_documents = []

            for file in uploaded_files:

                text = extract_document(file)

                if len(text.strip()) < 50:

                    st.warning(
                        f"{file.name}: Not enough readable text."
                    )

                    continue

                digest = hashlib.sha256(
                    file.getvalue()
                ).hexdigest()

                if not any(
                    doc["id"] == digest
                    for doc in new_documents
                ):

                    new_documents.append({
                        "id": digest,
                        "name": file.name,
                        "text": text
                    })

            if new_documents:

                try:

                    with st.spinner(
                        "Creating embeddings and FAISS index..."
                    ):

                        st.session_state.rag_store = build_rag_index(
                            new_documents
                        )

                        st.session_state.documents = new_documents

                    st.success(
                        f"{len(new_documents)} document(s) processed successfully!"
                    )

                except Exception as exc:

                    st.error(f"Processing failed: {exc}")

    if st.session_state.documents:

        st.divider()

        st.subheader("Processed Documents")

        for doc in st.session_state.documents:

            st.success(doc["name"])

            st.caption(
                f"{len(doc['text'].split())} words extracted"
            )

        if st.button("Clear Knowledge Base"):

            st.session_state.documents = []
            st.session_state.rag_store = None

            st.rerun()


# =====================================================
# SCAN HISTORY
# =====================================================

elif menu == "Scan History":

    st.title("📋 Security Scan History")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Scan History",
            csv,
            "cybershield_scan_history.csv",
            "text/csv"
        )

        if st.button("Clear Scan History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info("No scan history available.")


# =====================================================
# ABOUT
# =====================================================

elif menu == "About":

    st.title("ℹ️ About CyberShield AI")

    st.markdown("""
    ### CyberShield AI

    An intelligent cybersecurity platform powered by AI
    and Retrieval-Augmented Generation.

    **Core Technologies**

    - Python
    - Streamlit
    - Groq AI
    - Sentence Transformers
    - FAISS Vector Database
    - PDF / TXT Document Processing
    - Semantic Search

    **Main Objectives**

    - Suspicious URL analysis
    - Phishing awareness
    - Cybersecurity education
    - Security document retrieval
    - AI-powered security assistance

    **Important Security Notice**

    The URL scanner uses heuristic checks only.
    It does not connect to threat-intelligence databases
    and cannot confirm that a URL is malicious or safe.
    """)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>🛡️ CyberShield AI | Intelligent Cybersecurity Platform</center>",
    unsafe_allow_html=True
)
