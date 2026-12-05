"""Streamlit demo: upload transactions (creditcard.csv format) and flag suspected fraud.
Run:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.features import add_features

st.set_page_config(page_title="Fraud Detector", layout="wide")
st.title("💳 Credit Card Fraud Detector")

path = Path("models/best_model.joblib")
if not path.exists():
    st.error("No trained model found. Run `python train.py --csv data/creditcard.csv` first.")
    st.stop()
bundle = joblib.load(path)
st.caption(f"Model: **{bundle['name']}** | tuned threshold: **{bundle['threshold']}**")

file = st.file_uploader("Upload CSV with columns Time, V1..V28, Amount", type="csv")
threshold = st.slider("Decision threshold", 0.0, 1.0, float(min(bundle["threshold"], 1.0)), 0.01,
                      help="Lower = catch more fraud, but more false alarms.")

if file:
    df = pd.read_csv(file)
    df["fraud_probability"] = bundle["model"].predict_proba(add_features(df))[:, 1]
    df["flagged"] = df["fraud_probability"] >= threshold
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{len(df):,}")
    c2.metric("Flagged as fraud", f"{int(df['flagged'].sum()):,}")
    c3.metric("Flagged amount", f"{df.loc[df['flagged'], 'Amount'].sum():,.2f}")
    st.subheader("Highest-risk transactions")
    st.dataframe(df.sort_values("fraud_probability", ascending=False).head(50), use_container_width=True)
    if "Class" in df:
        from sklearn.metrics import classification_report
        st.subheader("Evaluation (labels found in file)")
        st.text(classification_report(df["Class"], df["flagged"].astype(int), zero_division=0))
    st.download_button("Download scored CSV", df.to_csv(index=False), "scored.csv")
