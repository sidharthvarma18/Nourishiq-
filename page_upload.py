import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib, os

def train_and_save(df):
    drop_cols = ["signup_intent","monthly_budget_inr"]
    drop_cols += [c for c in ["PC1","PC2","Cluster"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["signup_intent"]
    le_dict = {}
    X_enc = X.copy()
    for col in X_enc.select_dtypes("object").columns:
        le = LabelEncoder()
        X_enc[col] = le.fit_transform(X_enc[col].astype(str))
        le_dict[col] = le
    X_enc = X_enc.fillna(X_enc.median())
    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y.astype(str))
    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_enc, y_enc)
    joblib.dump((clf, le_dict, le_y, list(X_enc.columns)), "scorer_model.pkl")
    return clf, le_dict, le_y, list(X_enc.columns)

def load_model(df):
    if os.path.exists("scorer_model.pkl"):
        return joblib.load("scorer_model.pkl")
    return train_and_save(df)

def score_new_data(new_df, clf, le_dict, le_y, train_cols):
    X = new_df.copy()
    drop = ["signup_intent","monthly_budget_inr","PC1","PC2","Cluster"]
    X = X.drop(columns=[c for c in drop if c in X.columns], errors="ignore")
    for col in X.select_dtypes("object").columns:
        if col in le_dict:
            known = set(le_dict[col].classes_)
            X[col] = X[col].apply(lambda v: v if v in known else le_dict[col].classes_[0])
            X[col] = le_dict[col].transform(X[col].astype(str))
        else:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    for col in train_cols:
        if col not in X.columns:
            X[col] = 0
    X = X[train_cols].fillna(0)
    probs = clf.predict_proba(X)
    preds = clf.predict(X)
    labels = le_y.inverse_transform(preds)
    result = new_df.copy()
    result["Predicted_Intent"] = labels
    for i, cls in enumerate(le_y.classes_):
        result[f"Prob_{cls}"] = probs[:, i]
    result["Lead_Score"] = (result.get("Prob_Highly Likely", 0) * 100).round(1)
    return result

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("🚀 New Lead Scorer")
    st.markdown("Upload new survey responses to predict sign-up intent and score each lead.")
    st.markdown("---")

    with st.spinner("Loading model..."):
        clf, le_dict, le_y, train_cols = load_model(df)

    st.info("Upload a CSV with the same columns as the survey data. "
            "Missing columns will be auto-filled with defaults.")

    uploaded = st.file_uploader("Upload new respondents CSV", type="csv")

    if uploaded:
        new_df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(new_df)} new respondents")
    else:
        st.caption("No file uploaded — showing demo with 20 random respondents from training data.")
        new_df = df.sample(20, random_state=99).reset_index(drop=True)

    scored = score_new_data(new_df, clf, le_dict, le_y, train_cols)

    st.subheader("Scored Leads")
    display_cols = ["age","gender","city_tier","health_goal","income_band",
                    "Predicted_Intent","Lead_Score"]
    display_cols = [c for c in display_cols if c in scored.columns]
    st.dataframe(scored[display_cols].sort_values("Lead_Score", ascending=False),
                 use_container_width=True)

    st.subheader("Intent Distribution of New Leads")
    fig = px.pie(scored, names="Predicted_Intent", title="Predicted Sign-up Intent",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Lead Score Distribution")
    fig = px.histogram(scored, x="Lead_Score", nbins=20,
                       color_discrete_sequence=["#2ecc71"],
                       title="Lead Score Distribution (higher = more likely to sign up)")
    st.plotly_chart(fig, use_container_width=True)

    # Download
    csv = scored.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Scored Leads CSV", csv,
                       "scored_leads.csv", "text/csv")
