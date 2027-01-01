
import streamlit as st
import re
import ipaddress
from urllib.parse import urlparse
from groq import Groq

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
 background: radial-gradient(circle at top,#193568,#071326 55%,#030812);
 color: white;
}
h1,h2,h3 {color:#ffffff;}
.stButton>button {
 background:linear-gradient(90deg,#087cff,#00c6d7);
 color:white;
 border:0;
 border-radius:10px;
 font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ CyberShield AI")
st.caption("Advanced AI Cybersecurity & Threat Detection Platform")

st.sidebar.title("🛡️ CyberShield AI")
page = st.sidebar.radio("Navigation", [
    "Dashboard",
    "AI Security Chat",
    "URL Threat Scanner",
    "Email Security Analyzer",
    "Email Validator",
    "About"
])

def get_ai(question):
    key = st.secrets.get("GROQ_API_KEY", "")
    if not key:
        return "Groq API key is missing in Streamlit Secrets."

    client = Groq(api_key=key)

    system = """
You are CyberShield AI.
Only answer cybersecurity and online safety questions.
Reject unrelated questions.
Provide defensive security recommendations.
Never guarantee a URL or email is safe without sufficient evidence.
Do not provide instructions for hacking or stealing credentials.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question}
        ],
        temperature=0.2,
        max_tokens=1200
    )

    return response.choices[0].message.content

def scan_url(url):
    try:
        parsed = urlparse(
            url if "://" in url else "https://" + url
        )
        host = parsed.hostname or ""
        flags = []

        if parsed.scheme != "https":
            flags.append("HTTPS is not being used")

        try:
            ipaddress.ip_address(host)
            flags.append("URL uses an IP address")
        except ValueError:
            pass

        if "@" in parsed.netloc:
            flags.append("Suspicious user information in URL")

        if host.startswith("xn--"):
            flags.append("Punycode hostname detected")

        if len(host.split(".")) > 4:
            flags.append("Unusually deep subdomain")

        score = min(95, len(flags) * 25)

        risk = (
            "LOW" if score == 0 else
            "MEDIUM" if score <= 25 else
            "HIGH" if score <= 50 else
            "CRITICAL"
        )

        return host, flags, score, risk

    except Exception:
        return "Unknown", ["Invalid URL"], 75, "HIGH"


if page == "Dashboard":

    st.header("Security Operations Dashboard")

    a,b,c = st.columns(3)

    a.metric("AI Engine", "Groq")
    b.metric("Security", "Active")
    c.metric("Platform", "CyberShield")

    st.info(
        "Detect threats • Analyze risks • Stay secure"
    )

    st.markdown("""
    ### Platform Features

    - AI Cybersecurity Assistant
    - URL Threat Detection
    - Phishing Email Analysis
    - Email Validation
    - Defensive Security Recommendations
    """)


elif page == "AI Security Chat":

    st.header("🤖 AI Security Assistant")

    question = st.text_area(
        "Ask your cybersecurity question"
    )

    if st.button("Analyze Question"):

        if question.strip():

            with st.spinner("AI is analyzing..."):

                try:
                    answer = get_ai(question)
                    st.markdown(answer)

                except Exception as e:
                    st.error(f"AI Error: {e}")

        else:
            st.warning("Enter a question first.")


elif page == "URL Threat Scanner":

    st.header("🔗 URL Threat Scanner")

    url = st.text_input("Enter website URL")

    if st.button("Scan URL"):

        if url.strip():

            host, flags, score, risk = scan_url(url)

            st.subheader("Security Report")

            a,b = st.columns(2)
            a.metric("Risk Level", risk)
            b.metric("Risk Score", f"{score}/100")

            st.write("Hostname:", host)

            st.write("Detection Indicators")

            for flag in flags:
                st.warning(flag)

            st.caption(
                "Static checks only. This scan does not prove a website is safe."
            )


elif page == "Email Security Analyzer":

    st.header("✉️ Email Security Analyzer")

    sender = st.text_input("Sender Email")
    subject = st.text_input("Email Subject")
    body = st.text_area("Email Body")

    if st.button("Analyze Email"):

        if sender and body:

            prompt = f"""
            Analyze this email for phishing and scam indicators.
            Sender: {sender}
            Subject: {subject}
            Body: {body}
            Give evidence and safe recommendations.
            """

            with st.spinner("Analyzing email..."):

                try:
                    st.markdown(get_ai(prompt))

                except Exception as e:
                    st.error(str(e))

        else:
            st.warning("Enter sender and email body.")


elif page == "Email Validator":

    st.header("📧 Email Validator")

    email = st.text_input("Enter Email Address")

    if st.button("Validate"):

        valid = bool(
            re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+",
                email.strip()
            )
        )

        if valid:
            st.success("Email format appears valid.")
        else:
            st.error("Invalid email format.")

        st.caption(
            "Format validation does not confirm mailbox existence."
        )


elif page == "About":

    st.header("About CyberShield AI")

    st.write("""
    CyberShield AI is an AI-powered defensive
    cybersecurity platform.

    Technology:
    - Python
    - Streamlit
    - Groq AI
    - Cybersecurity Rule Engine

    Mission:
    Detect threats, analyze risks and
    promote safer digital decisions.
    """)
