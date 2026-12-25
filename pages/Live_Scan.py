import base64, time, requests
import streamlit as st

API = "https://www.virustotal.com/api/v3"

def vt_scan(url):
    h = {"x-apikey": st.secrets["VT_API_KEY"]}
    uid = base64.urlsafe_b64encode(url.encode()).decode().strip("=")
    r = requests.get(f"{API}/urls/{uid}", headers=h, timeout=20)
    if r.status_code == 200:
        return r.json()["data"]["attributes"]["last_analysis_stats"]
    if r.status_code != 404:
        r.raise_for_status()
    r = requests.post(f"{API}/urls", headers=h, data={"url": url}, timeout=20)
    r.raise_for_status()
    aid = r.json()["data"]["id"]
    for _ in range(3):
        time.sleep(15)
        r = requests.get(f"{API}/analyses/{aid}", headers=h, timeout=20)
        r.raise_for_status()
        a = r.json()["data"]["attributes"]
        if a["status"] == "completed":
            return a["stats"]

link = st.text_input("Live scan ke liye URL")
if st.button("Scan URL") and link:
    try:
        s = vt_scan(link)
        if not s:
            st.info("Scan jari hai, thori der baad dobara try karen.")
        elif s["malicious"] or s["suspicious"]:
            st.error(f"Khatra: {s['malicious']} malicious, {s['suspicious']} suspicious")
        else:
            st.success("Kisi engine ne flag nahi kiya (phir bhi guarantee nahi).")
    except Exception:
        st.warning("Scan nahi ho saka. API key ya limit check karen.")
