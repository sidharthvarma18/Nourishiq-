import streamlit as st

st.set_page_config(page_title="NourishIQ Dashboard", page_icon="🥗", layout="wide")

import os, sys
if not os.path.exists("survey_data.csv"):
    import generate_data  # noqa

pages = {
    "🏠 Home": "page_home",
    "📊 Descriptive Analysis": "page_descriptive",
    "🔍 Diagnostic (Clustering)": "page_diagnostic",
    "🤖 Predictive (Classification)": "page_predictive",
    "📋 Association Rules": "page_arm",
    "📈 Regression (Budget)": "page_regression",
    "🚀 New Lead Scorer": "page_upload",
}

st.sidebar.title("NourishIQ")
st.sidebar.caption("Data-Driven Health App Analytics")
st.sidebar.markdown("---")
choice = st.sidebar.radio("Navigate", list(pages.keys()))

module = __import__(pages[choice])
module.show()
