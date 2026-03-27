import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("🔍 Diagnostic Analysis — Customer Clustering")
    st.markdown("K-Means clustering to identify distinct customer personas.")
    st.markdown("---")

    cluster_cols = ["age","bmi","activity_level","health_goal","diet_preference",
                    "income_band","city_tier","health_motivation","health_personality",
                    "data_sharing_comfort","paid_for_wellness_before","nps_score"]
    sub = df[cluster_cols].copy()
    le = LabelEncoder()
    for col in sub.select_dtypes("object").columns:
        sub[col] = le.fit_transform(sub[col].astype(str))
    sub = sub.fillna(sub.median())
    scaler = StandardScaler()
    X = scaler.fit_transform(sub)

    # Elbow
    st.subheader("Elbow Curve — Optimal Clusters")
    inertias = []
    K = range(2,10)
    for k in K:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    fig = px.line(x=list(K), y=inertias, markers=True,
                  labels={"x":"Number of Clusters","y":"Inertia"},
                  title="Elbow Method",
                  color_discrete_sequence=["#e74c3c"])
    st.plotly_chart(fig, use_container_width=True)

    n_clusters = st.slider("Select number of clusters", 2, 8, 5)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["Cluster"] = km.fit_predict(X).astype(str)

    # PCA scatter
    st.subheader("Customer Segments (PCA View)")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    df["PC1"], df["PC2"] = coords[:,0], coords[:,1]
    fig = px.scatter(df, x="PC1", y="PC2", color="Cluster",
                     hover_data=["age_group","health_goal","income_band"],
                     title="Customer Clusters in 2D",
                     color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig, use_container_width=True)

    # Persona cards
    st.subheader("Cluster Persona Cards")
    persona_names = ["🏃 Fitness Enthusiast","💼 Busy Professional",
                     "🏠 Health-Conscious Homemaker","📚 Budget Student",
                     "🏥 Chronic Condition Manager","🌟 Wellness Explorer",
                     "🎯 Goal-Driven Athlete","💡 Curious Beginner"]
    offers = [
        "Pro tier + Gym workouts + Form AI",
        "Travel diet mode + Quick meal plans + Reminders",
        "Family plan + Indian recipes + Hydration tracker",
        "Free tier + Student discount + Home workouts",
        "Medical diet plans + Doctor-approved content",
        "Full pro bundle + Weekly reports",
        "Advanced workout + Macro tracking + Progress reports",
        "Free trial + Simple meal plans + BMI tracker"
    ]
    cols = st.columns(min(n_clusters, 3))
    for i in range(n_clusters):
        sub_c = df[df["Cluster"]==str(i)]
        with cols[i % 3]:
            st.markdown(f"""
<div style="border:2px solid #2ecc71;border-radius:10px;padding:15px;margin:8px 0">
<h4>{persona_names[i % len(persona_names)]}</h4>
<b>Cluster {i}</b> — {len(sub_c)} respondents<br>
<b>Avg Age:</b> {sub_c['age'].mean():.0f} yrs<br>
<b>Top Goal:</b> {sub_c['health_goal'].mode()[0]}<br>
<b>Income:</b> {sub_c['income_band'].mode()[0]}<br>
<b>City:</b> {sub_c['city_tier'].mode()[0]}<br>
<b>🎯 Recommended Offer:</b><br><i>{offers[i % len(offers)]}</i>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Cluster Size Distribution")
    fig = px.bar(df["Cluster"].value_counts().reset_index(),
                 x="Cluster", y="count", color="Cluster",
                 color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig, use_container_width=True)
