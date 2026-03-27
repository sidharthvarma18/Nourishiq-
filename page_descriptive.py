import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("📊 Descriptive Analysis")
    st.markdown("Understanding who our survey respondents are.")
    st.markdown("---")

    # BMI distribution
    st.subheader("BMI Distribution")
    fig = px.histogram(df[df.bmi.between(10,50)], x="bmi", nbins=40,
                       color_discrete_sequence=["#2ecc71"],
                       title="BMI Distribution (outliers removed for display)")
    fig.add_vline(x=18.5, line_dash="dash", line_color="blue", annotation_text="Underweight")
    fig.add_vline(x=25, line_dash="dash", line_color="orange", annotation_text="Overweight")
    fig.add_vline(x=30, line_dash="dash", line_color="red", annotation_text="Obese")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x="activity_level", color="gender",
                           barmode="group", title="Activity Level by Gender",
                           color_discrete_sequence=px.colors.qualitative.Set1)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.pie(df, names="diet_preference", title="Diet Preference Split",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)

    # Service interest heatmap
    st.subheader("Service Interest Heatmap by Age Group")
    svc_cols = [c for c in df.columns if c.startswith("interest_")]
    svc_labels = [c.replace("interest_","").replace("_"," ") for c in svc_cols]
    heat_data = []
    for ag in df["age_group"].unique():
        sub = df[df["age_group"]==ag]
        row = [(sub[c]=="Yes").mean()*100 for c in svc_cols]
        heat_data.append(row)
    age_groups = list(df["age_group"].unique())
    fig = go.Figure(data=go.Heatmap(
        z=heat_data, x=svc_labels, y=age_groups,
        colorscale="YlGn", text=[[f"{v:.0f}%" for v in row] for row in heat_data],
        texttemplate="%{text}"
    ))
    fig.update_layout(title="% Interested in Each Service by Age Group")
    st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.box(df[df.monthly_budget_inr < 4000], x="income_band",
                     y="monthly_budget_inr", title="Budget vs Income Band",
                     color="income_band",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(xaxis_tickangle=-20, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        fig = px.histogram(df, x="occupation", color="city_tier",
                           barmode="stack", title="Occupation by City Tier",
                           color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_layout(xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Health Conditions Distribution")
    fig = px.bar(df["health_conditions"].value_counts().reset_index(),
                 x="health_conditions", y="count",
                 color="health_conditions",
                 color_discrete_sequence=px.colors.qualitative.Vivid)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
