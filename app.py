import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train_model import clean_text

st.set_page_config(page_title="TicketIQ | Support Ticket Triage", page_icon="🎫", layout="wide")

st.markdown("""
<style>
.stApp { background:#f4f7fc; }
.block-container { max-width:1200px; padding-top:1.5rem; }
h1,h2,h3 { color:#172554; font-weight:700; }
section[data-testid="stSidebar"] { background:#101d35; }
section[data-testid="stSidebar"] * { color:#e2e8f0; }
div[data-testid="stMetric"] { background:white; border:1px solid #e2e8f0;
    padding:18px; border-radius:14px; }
div.stButton > button[kind="primary"] { background:#2563eb; color:white;
    border-radius:10px; height:46px; font-weight:600; border:none; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    cat = joblib.load("category_model.pkl")
    pri = joblib.load("priority_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    try:
        with open("metrics.json") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        metrics = {}
    return cat, pri, tfidf, metrics


try:
    cat_model, pri_model, tfidf, metrics = load_assets()
except FileNotFoundError:
    st.error("Model files not found. Run `python generate_dataset.py` then `python train_model.py` first.")
    st.stop()

TEAM = {"Billing": "Finance Team", "Technical": "Engineering Support",
        "Account": "Account Security Team", "Delivery": "Logistics Team",
        "General": "General Help Desk"}
SLA = {"High": "Respond within 1 hour", "Medium": "Respond within 8 hours",
       "Low": "Respond within 48 hours"}

EXAMPLES = {
    "Select a sample ticket": "",
    "Billing": "I was charged twice for my premium plan this month, please refund me",
    "Technical": "URGENT! The app crashes every time I open the dashboard, my business is stopped",
    "Account": "Someone logged in to my account without permission, I need this fixed immediately!!!",
    "Delivery": "My order has not arrived yet, no rush but can you check the tracking",
    "General": "Just curious, is there a student discount available for your software?",
}


def explain(model, text_vec, class_name, top_n=6):
    """Words that pushed the prediction toward class_name (coef * tfidf value)."""
    idx = list(model.classes_).index(class_name)
    contrib = text_vec.toarray()[0] * model.coef_[idx]
    names = tfidf.get_feature_names_out()
    order = np.argsort(contrib)[::-1][:top_n]
    return [(names[i], float(contrib[i])) for i in order if contrib[i] > 0]


def on_sample():
    st.session_state.ticket = EXAMPLES[st.session_state.sample]


st.session_state.setdefault("ticket", "")
st.session_state.setdefault("history", [])

with st.sidebar:
    st.title("🎫 TicketIQ")
    st.caption("SUPPORT TICKET TRIAGE ASSISTANT")
    st.divider()
    st.write("**Task:** Multi-output text classification")
    st.write("**Features:** TF-IDF (1-2 grams)")
    st.write("**Models:** Logistic Regression x2")
    st.write("**Outputs:** Category + Priority")
    st.divider()
    if metrics:
        st.write("**Test accuracy**")
        st.write(f"Category: {metrics['category']['accuracy']*100:.1f}%")
        st.write(f"Priority: {metrics['priority']['accuracy']*100:.1f}%")
    st.caption("Version 1.0 | NLP Project")

st.title("🎫 TicketIQ")
st.subheader("Automatic Support Ticket Triage")
st.write("Paste a customer message. The model routes it to the right team, "
         "assigns a priority, and shows the words behind its decision.")
st.divider()

left, right = st.columns([1.5, 1])
with left:
    with st.container(border=True):
        st.markdown("### ✉️ Ticket Input")
        st.selectbox("Sample tickets", list(EXAMPLES), key="sample", on_change=on_sample)
        ticket = st.text_area("Customer message", key="ticket", height=160,
                              placeholder="Type or paste a customer message...")
        go = st.button("🔍 Triage Ticket", type="primary", use_container_width=True)
with right:
    with st.container(border=True):
        st.markdown("### ⚡ How It Works")
        st.write("**01. Clean text** – lowercase, remove URLs, punctuation, numbers")
        st.write("**02. TF-IDF** – words and word pairs become numbers")
        st.write("**03. Two classifiers** – one for category, one for priority")
        st.write("**04. Explain** – top contributing words are highlighted")

if go:
    if not ticket.strip():
        st.warning("Please enter a ticket message.")
    else:
        cleaned = clean_text(ticket)
        vec = tfidf.transform([cleaned])
        cat = cat_model.predict(vec)[0]
        pri = pri_model.predict(vec)[0]
        cat_p = cat_model.predict_proba(vec)[0]
        pri_p = pri_model.predict_proba(vec)[0]

        st.divider()
        st.subheader("📊 Triage Result")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Category", cat)
        c2.metric("Priority", pri)
        c3.metric("Route To", TEAM[cat])
        c4.metric("Suggested SLA", SLA[pri].replace("Respond within ", ""))

        if pri == "High":
            st.error(f"🚨 High priority – {SLA[pri].lower()}.")
        elif pri == "Medium":
            st.warning(f"⏱️ Medium priority – {SLA[pri].lower()}.")
        else:
            st.success(f"🟢 Low priority – {SLA[pri].lower()}.")

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.markdown("### Category probabilities")
                st.bar_chart(pd.Series(cat_p * 100, index=cat_model.classes_))
        with p2:
            with st.container(border=True):
                st.markdown("### Priority probabilities")
                st.bar_chart(pd.Series(pri_p * 100, index=pri_model.classes_))

        st.subheader("🔎 Why this prediction?")
        e1, e2 = st.columns(2)
        for col, label, model, pred in [(e1, "category", cat_model, cat), (e2, "priority", pri_model, pri)]:
            with col:
                with st.container(border=True):
                    st.markdown(f"**Top words for {label}: {pred}**")
                    words = explain(model, vec, pred)
                    if words:
                        st.dataframe(pd.DataFrame(words, columns=["Word / phrase", "Influence"]),
                                     hide_index=True, use_container_width=True)
                    else:
                        st.caption("No known words matched. Try more detail.")

        with st.expander("Text preprocessing details"):
            st.write("**Original:**", ticket)
            st.code(cleaned)
            st.write("**Feature vector shape:**", vec.shape)

        st.session_state.history.insert(0, {"Ticket": ticket[:70], "Category": cat,
                                            "Priority": pri, "Route": TEAM[cat]})

if st.session_state.history:
    st.divider()
    st.subheader("🗂️ Session Triage Log")
    log = pd.DataFrame(st.session_state.history)
    st.dataframe(log, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download log (CSV)", log.to_csv(index=False), "triage_log.csv", "text/csv")

st.divider()
st.caption("🎫 TicketIQ | Python • Scikit-learn • TF-IDF • Streamlit  —  Educational demo.")
