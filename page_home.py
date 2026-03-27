import streamlit as st
import pandas as pd
import plotly.express as px

def show():
    df = pd.read_csv("survey_data.csv")

    st.title("🥗 NourishIQ — Business Intelligence Dashboard")
    st.caption("Data-driven decision making for India's health & wellness app")
    st.markdown("---")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Respondents", f"{len(df):,}")
    c2.metric("Avg Age", f"{df['age'].median():.0f} yrs")
    c3.metric("Avg BMI", f"{df['bmi'].median():.1f}")
    high = (df["signup_intent"]=="Highly Likely").sum()
    c4.metric("High Intent", f"{high:,}", f"{high/len(df)*100:.1f}%")
    c5.metric("Avg Budget", f"₹{df['monthly_budget_inr'].median():.0f}/mo")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(df, names="signup_intent", title="Sign-up Intent Distribution",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(df, x="age_group", color="signup_intent",
                           barmode="group", title="Intent by Age Group",
                           color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.pie(df, names="city_tier", title="City Tier Distribution",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        fig = px.bar(df["health_goal"].value_counts().reset_index(),
                     x="health_goal", y="count", title="Top Health Goals",
                     color="health_goal",
                     color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(50), use_container_width=True)
