import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)
import joblib, os

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("🤖 Predictive Analysis — Sign-up Intent Classification")
    st.markdown("Random Forest classifier predicting whether a customer will sign up.")
    st.markdown("---")

    drop_cols = ["signup_intent","monthly_budget_inr","PC1","PC2","Cluster"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    X_raw = df.drop(columns=drop_cols)
    y_raw = df["signup_intent"]

    le_dict = {}
    X_enc = X_raw.copy()
    for col in X_enc.select_dtypes("object").columns:
        le = LabelEncoder()
        X_enc[col] = le.fit_transform(X_enc[col].astype(str))
        le_dict[col] = le
    X_enc = X_enc.fillna(X_enc.median())

    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y_raw.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y_enc, test_size=0.25, random_state=42, stratify=y_enc)

    if os.path.exists("rf_model.pkl"):
        clf = joblib.load("rf_model.pkl")
    else:
        with st.spinner("Training Random Forest..."):
            clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
            clf.fit(X_train, y_train)
            joblib.dump(clf, "rf_model.pkl")

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc*100:.1f}%")
    c2.metric("Precision", f"{prec*100:.1f}%")
    c3.metric("Recall", f"{rec*100:.1f}%")
    c4.metric("F1-Score", f"{f1*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        labels = le_y.classes_
        fig = px.imshow(cm, x=labels, y=labels, text_auto=True,
                        color_continuous_scale="Blues",
                        title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("ROC Curves")
        fig = go.Figure()
        colors = ["#e74c3c","#2ecc71","#3498db"]
        for i, cls in enumerate(le_y.classes_):
            from sklearn.preprocessing import label_binarize
            y_bin = (y_test == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_prob[:,i])
            roc_auc = auc(fpr, tpr)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"{cls} (AUC={roc_auc:.2f})",
                                     line=dict(color=colors[i%3])))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                  line=dict(dash="dash", color="grey")))
        fig.update_layout(title="ROC Curves (One-vs-Rest)",
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance (Top 20)")
    fi = pd.DataFrame({"Feature": X_enc.columns,
                        "Importance": clf.feature_importances_})
    fi = fi.sort_values("Importance", ascending=False).head(20)
    fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Greens",
                 title="Top 20 Most Important Features")
    fig.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
