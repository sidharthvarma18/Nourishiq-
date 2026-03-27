import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

@st.cache_data
def load_data():
    import streamlit as st
    df = pd.read_csv("survey_data.csv")
    return df

def encode_df(df):
    df2 = df.copy()
    le = LabelEncoder()
    for col in df2.select_dtypes(include="object").columns:
        df2[col] = le.fit_transform(df2[col].astype(str))
    return df2

def get_feature_cols():
    drop = ["signup_intent","monthly_budget_inr"]
    return drop

INCOME_MAP = {
    "Below ₹15,000": 10000,
    "₹15,000–30,000": 22000,
    "₹30,000–60,000": 45000,
    "₹60,000–1,00,000": 80000,
    "Above ₹1,00,000": 130000
}
