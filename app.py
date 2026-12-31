
import os
import re
import socket
import ipaddress
from datetime import datetime
from urllib.parse import urlparse

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader

import faiss
from sentence_transformers import SentenceTransformer


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# MODERN UI
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #07111f;
    color: #e6f1ff;
}

section[data-testid="stSidebar"] {
    background: #091827;
    border-right: 1px solid #16364b;
}

h1, h2, h3 {
    color: #35d9ff !important;
}

.hero {
    background: linear-gradient(120deg,#102a43,#0b192b);
    border: 1px solid #16445e;
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 22px;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #a8c4d8;
    font-size: 15px;
}

.metric-card {
    background: linear-gradient(145deg,#10243a,#0b1a2b);
    border: 1px solid #17425a;
    border-radius: 15px;
    padding: 18px;
    min-height: 115px;
}

.metric-title {
    color: #91abc1;
    font-size: 13px;
}

.metric-value {
    color: #38d9ff;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.module-card {
    background: #10243a;
    border: 1px solid #17415b;
    padding: 20px;
    border-radius: 16px;
    min-height: 135px;
}

div.stButton > button {
    background: linear-gradient(90deg,#087ea4,#00b8a9);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover {
    border: 1px solid #38d9ff;
    color: white;
}

div[data-testid="stMetric"] {
    background: #10243a;
    border: 1px solid #17415b;
    border-radius: 13px;
    padding: 15px;
}

div[data-testid="stMetricValue"] {
    color: #38d9ff;
}

.stTextArea textarea, .stTextInput input {
    background: #0c1d30;
    color: white;
    border: 1px solid #21465f;
    border-radius: 9px;
}

hr {
    border-color: #1b3a50;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "history": [],
    "documents": [],
    "chunks": [],
    "faiss_index": None,
    "embedding_model": None,
    "embedding_count": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# GROQ API
# ==================================================

def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY", "")


def ask_ai(prompt, system_prompt=None):

    key = get_api_key()

    if not key:
        return "GROQ_API_KEY is missing. Configure Streamlit Secrets."

    try:
        client = Groq(api_key=key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt or
                    "You are CyberShield AI, an expert cybersecurity assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=1800
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Groq API Error: {str(e)}"


# ==================================================
# EMBEDDING MODEL
# ==================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# ==================================================
# PDF / TXT EXTRACTION
# ==================================================

def extract_document(file):

    try:

        if file.name.lower().endswith(".pdf"):

            reader = PdfReader(file)

            pages = [
                page.extract_text() or ""
                for page in reader.pages
            ]

            return "\n".join(pages)

        if file.name.lower().endswith(".txt"):

            return file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

    except Exception as e:
        st.error(f"Extraction error: {e}")

    return ""


# ==================================================
# INTELLIGENT CHUNKING
# ==================================================

def create_chunks(text, chunk_size=180, overlap=40):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==================================================
# EMBEDDING GENERATION
# ==================================================

def generate_embeddings(chunks):

    model = load_embedding_model()

    vectors = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return np.asarray(vectors, dtype="float32")


# ==================================================
# FAISS VECTOR DATABASE
# ==================================================

def create_faiss_database(chunks):

    if not chunks:
        raise ValueError("No text chunks available.")

    vectors = generate_embeddings(chunks)

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    st.session_state.faiss_index = index
    st.session_state.chunks = chunks
    st.session_state.embedding_count = len(chunks)
    st.session_state.embedding_model = load_embedding_model()

    return len(chunks)


# ==================================================
# KEYWORD SEARCH
# ==================================================

def keyword_search(query, chunks, top_k=5):

    query_words = set(
        re.findall(r"\w+", query.lower())
    )

    scores = []

    for i, chunk in enumerate(chunks):

        words = set(
            re.findall(r"\w+", chunk.lower())
        )

        if not words:
            continue

        overlap = len(query_words.intersection(words))

        score = overlap / max(len(query_words), 1)

        if score > 0:
            scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:top_k]


# ==================================================
# ADVANCED HYBRID RETRIEVER
# ==================================================

def retrieve_documents(query, top_k=5):

    index = st.session_state.faiss_index
    chunks = st.session_state.chunks
    model = st.session_state.embedding_model

    if index is None or not chunks or model is None:
        return []

    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    query_vector = np.asarray(
        query_vector,
        dtype="float32"
    )

    vector_scores, vector_indices = index.search(
        query_vector,
        min(top_k * 2, len(chunks))
    )

    # Reciprocal Rank Fusion
    combined = {}

    for rank, idx in enumerate(vector_indices[0]):

        if idx >= 0:
            combined[idx] = combined.get(idx, 0) + (
                1 / (60 + rank + 1)
            )

    keyword_results = keyword_search(
        query,
        chunks,
        top_k * 2
    )

    for rank, (idx, score) in enumerate(keyword_results):

        combined[idx] = combined.get(idx, 0) + (
            1 / (60 + rank + 1)
        )

    ranked = sorted(
        combined.items(),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for idx, score in ranked[:top_k]:

        results.append({
            "text": chunks[idx],
            "score": score,
            "chunk_id": idx
        })

    return results


# ==================================================
# RAG ANSWER GENERATOR
# ==================================================

def generate_rag_answer(question):

    results = retrieve_documents(question, top_k=5)

    if not results:
        return (
            "No relevant document context was found. "
            "Please upload and process your documents first."
        )

    context = "\n\n".join(
        result["text"] for result in results
    )

    prompt = f"""
You are an Advanced RAG Cybersecurity Assistant.

Answer the user's question using the retrieved document context.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

INSTRUCTIONS:
1. Prioritise the retrieved context.
2. Do not invent document information.
3. Explain answers clearly and professionally.
4. If context is insufficient, say so.
5. Give practical cybersecurity recommendations.
"""

    return ask_ai(prompt)


# ==================================================
# URL SCANNER
# ==================================================

def scan_url(url):

    url = url.strip()

    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url

    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    score = 0
    findings = []

    if not hostname:
        return 100, "Critical", ["Invalid URL."]

    if parsed.scheme != "https":
        score += 15
        findings.append("HTTPS is not used.")

    try:
        ipaddress.ip_address(hostname)
        score += 30
        findings.append("Direct IP address detected.")
    except ValueError:
        pass

    if "@" in url:
        score += 25
        findings.append("URL contains @ symbol.")

    if len(url) > 100:
        score += 10
        findings.append("Unusually long URL.")

    if hostname.count("-") >= 3:
        score += 10
        findings.append("Multiple hyphens detected.")

    suspicious = [
        "login", "verify", "password",
        "account", "banking", "secure"
    ]

    for word in suspicious:
        if word in url.lower():
            score += 5
            findings.append(f"Suspicious keyword: {word}")

    shorteners = [
        "bit.ly", "tinyurl.com", "t.co"
    ]

    if any(x in hostname.lower() for x in shorteners):
        score += 25
        findings.append("URL shortener detected.")

    score = min(score, 100)

    risk = (
        "Critical" if score >= 70 else
        "High" if score >= 45 else
        "Medium" if score >= 20 else
        "Low"
    )

    if not findings:
        findings.append("No obvious suspicious indicators detected.")

    return score, risk, findings


# ==================================================
# EMAIL SCANNER
# ==================================================

def scan_email(sender, subject, body):

    text = (
        sender + " " + subject + " " + body
    ).lower()

    score = 0
    findings = []

    phrases = {
        "account suspended": 20,
        "verify your account": 15,
        "urgent action required": 15,
        "click here immediately": 15,
        "send your otp": 25,
        "share your password": 25,
        "you have won": 15,
        "claim your prize": 15,
        "payment failed": 10,
        "unusual activity": 10,
        "confirm your password": 20
    }

    for phrase, points in phrases.items():

        if phrase in text:
            score += points
            findings.append(
                f"Suspicious phrase: {phrase}"
            )

    links = re.findall(
        r'https?://[^\s<>"\']+',
        body,
        flags=re.I
    )

    for link in links:

        link_score, link_risk, _ = scan_url(link)

        if link_score >= 45:
            score += 15
            findings.append(
                f"Potentially suspicious link: {link}"
            )

    if re.search(
        r'\.(exe|scr|bat|cmd|apk|msi)\b',
        text
    ):
        score += 25
        findings.append("Potentially dangerous attachment.")

    if sender and not re.match(
        r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        sender
    ):
        score += 20
        findings.append("Invalid sender email format.")

    score = min(score, 100)

    risk = (
        "Critical" if score >= 70 else
        "High" if score >= 45 else
        "Medium" if score >= 20 else
        "Low"
    )

    if not findings:
        findings.append("No obvious phishing indicators found.")

    return score, risk, findings, links


# ==================================================
# SAVE HISTORY
# ==================================================

def save_history(scan_type, target, risk):

    st.session_state.history.append({
        "type": scan_type,
        "target": target,
        "risk": risk,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M")
    })


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ CyberShield AI</h1>
    <p>
    Advanced RAG Powered Intelligent Cybersecurity
    & Threat Detection Platform
    </p>
    <p>AI Intelligence • Threat Detection • Vector Search</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("## 🛡️ CyberShield AI")

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Dashboard",
            "URL Scanner",
            "Email Security",
            "AI Security Assistant",
            "Knowledge Base",
            "Scan History",
            "About"
        ]
    )

    st.divider()

    st.caption("Advanced RAG Architecture")
    st.caption("Groq AI + FAISS + Embeddings")


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("Security Overview")

    total = len(st.session_state.history)

    threats = sum(
        1 for x in st.session_state.history
        if x["risk"] in ["High", "Critical"]
    )

    low_risk = sum(
        1 for x in st.session_state.history
        if x["risk"] == "Low"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Scans", total)
    c2.metric("Threats Detected", threats)
    c3.metric("Low Risk", low_risk)
    c4.metric("Vector Chunks", st.session_state.embedding_count)

    st.markdown("### Security Modules")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="module-card">
        <h3>🔗 URL Scanner</h3>
        <p>Suspicious URL analysis and risk scoring.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="module-card">
        <h3>🧠 Advanced RAG</h3>
        <p>Embeddings, FAISS and hybrid retrieval.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="module-card">
        <h3>📧 Email Security</h3>
        <p>Phishing email and malicious link analysis.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="module-card">
        <h3>🤖 AI Assistant</h3>
        <p>Context-aware cybersecurity answers.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Recent Activity")

    for item in reversed(st.session_state.history[-5:]):
        st.write(
            f"**{item['type']}** | {item['target']} | "
            f"{item['risk']} | {item['time']}"
        )


# ==================================================
# URL SCANNER PAGE
# ==================================================

elif page == "URL Scanner":

    st.title("🔗 URL Threat Detection")

    url = st.text_input(
        "Enter website URL",
        placeholder="https://example.com"
    )

    if st.button("Scan Website", use_container_width=True):

        if not url.strip():
            st.warning("Enter a URL first.")

        else:

            score, risk, findings = scan_url(url)

            save_history("URL", url, risk)

            c1, c2 = st.columns(2)

            c1.metric("Risk Score", f"{score}/100")
            c2.metric("Risk Level", risk)

            st.progress(score / 100)

            for finding in findings:
                st.warning(finding)

            st.info(
                "This is a heuristic scan, not a verified "
                "threat-intelligence verdict."
            )


# ==================================================
# EMAIL SECURITY PAGE
# ==================================================

elif page == "Email Security":

    st.title("📧 Email Phishing Detection")

    sender = st.text_input("Sender Email")
    subject = st.text_input("Email Subject")

    body = st.text_area(
        "Paste Email Content",
        height=220
    )

    if st.button("Analyse Email", use_container_width=True):

        if not body.strip():
            st.warning("Paste email content.")

        else:

            score, risk, findings, links = scan_email(
                sender, subject, body
            )

            save_history("Email", sender or subject or "Email", risk)

            c1, c2 = st.columns(2)

            c1.metric("Risk Score", f"{score}/100")
            c2.metric("Threat Level", risk)

            st.progress(score / 100)

            for finding in findings:
                st.warning(finding)

            if links:
                st.markdown("### Extracted Links")

                for link in links:
                    st.code(link)

            if st.button("Get AI Email Explanation"):

                prompt = f"""
                Analyse this email for phishing indicators.

                Sender: {sender}
                Subject: {subject}
                Body: {body}

                Rule-based score: {score}/100
                Risk level: {risk}

                Explain the risks and recommended actions.
                Do not claim that the sender is authenticated.
                """

                with st.spinner("AI analysing email..."):
                    st.markdown(ask_ai(prompt))


# ==================================================
# AI ASSISTANT
# ==================================================

elif page == "AI Security Assistant":

    st.title("🤖 AI Security Assistant")

    question = st.text_area(
        "Ask a cybersecurity question",
        height=130,
        placeholder="Explain phishing attacks..."
    )

    mode = st.radio(
        "Answer Mode",
        ["Advanced RAG (My Documents)", "General AI"]
    )

    if st.button("Generate Answer", use_container_width=True):

        if not question.strip():
            st.warning("Enter your question.")

        else:

            with st.spinner("Generating answer..."):

                if mode == "Advanced RAG (My Documents)":

                    if st.session_state.faiss_index is None:
                        st.warning(
                            "Upload and process documents first."
                        )
                    else:
                        answer = generate_rag_answer(question)
                        st.markdown(answer)

                else:
                    st.markdown(ask_ai(question))


# ==================================================
# KNOWLEDGE BASE
# ==================================================

elif page == "Knowledge Base":

    st.title("📚 Advanced RAG Knowledge Base")

    st.write(
        "Upload cybersecurity PDF or TXT documents "
        "to build your FAISS vector database."
    )

    files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not files:
            st.warning("Upload documents first.")

        else:

            documents = []

            with st.spinner("Extracting document text..."):

                for file in files:

                    text = extract_document(file)

                    if text.strip():
                        documents.append(text)

            if documents:

                chunks = []

                for document in documents:
                    chunks.extend(create_chunks(document))

                try:

                    with st.spinner(
                        "Generating embeddings and building FAISS index..."
                    ):

                        count = create_faiss_database(chunks)

                    st.session_state.documents = [
                        file.name for file in files
                    ]

                    st.success(
                        f"Successfully indexed {count} chunks!"
                    )

                except Exception as e:
                    st.error(f"Indexing error: {e}")

            else:
                st.error("No readable text extracted.")

    st.divider()

    c1, c2 = st.columns(2)

    c1.metric(
        "Indexed Chunks",
        st.session_state.embedding_count
    )

    c2.metric(
        "Vector Database",
        "Ready" if st.session_state.faiss_index is not None
        else "Not Built"
    )

    if st.session_state.documents:

        st.markdown("### Uploaded Documents")

        for name in st.session_state.documents:
            st.write(f"📄 {name}")

    if st.session_state.faiss_index is not None:

        st.markdown("### Test Your Retriever")

        query = st.text_input(
            "Search your knowledge base"
        )

        if st.button("Retrieve Relevant Chunks"):

            if query.strip():

                results = retrieve_documents(query)

                for i, result in enumerate(results, 1):

                    with st.expander(
                        f"Retrieved Chunk {i} | Score {result['score']:.4f}"
                    ):
                        st.write(result["text"])


# ==================================================
# SCAN HISTORY
# ==================================================

elif page == "Scan History":

    st.title("📊 Security Activity History")

    if not st.session_state.history:

        st.info("No scans available.")

    else:

        for item in reversed(st.session_state.history):

            with st.container(border=True):

                st.write(f"**Type:** {item['type']}")
                st.write(f"**Target:** {item['target']}")
                st.write(f"**Risk:** {item['risk']}")
                st.caption(item["time"])

        if st.button("Clear History"):

            st.session_state.history = []
            st.rerun()


# ==================================================
# ABOUT
# ==================================================

elif page == "About":

    st.title("About CyberShield AI")

    st.markdown("""
    CyberShield AI is an AI-powered cybersecurity platform.

    **Technology Stack**

    - Python
    - Streamlit
    - Groq LLM
    - Sentence Transformers
    - Embeddings
    - FAISS Vector Database
    - Hybrid Retriever
    - Retrieval-Augmented Generation

    **Security Modules**

    - URL Threat Detection
    - Email Phishing Detection
    - AI Security Assistant
    - PDF/TXT Knowledge Base
    - Semantic Vector Search
    - Keyword Search
    - Hybrid Retrieval
    """)

    st.warning(
        "This application is an educational security assistant. "
        "It does not guarantee that websites or emails are safe."
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<hr>
<div style="text-align:center;color:#829bb2;padding:15px;">
🛡️ CyberShield AI | Advanced RAG Cybersecurity Platform
</div>
""", unsafe_allow_html=True)
