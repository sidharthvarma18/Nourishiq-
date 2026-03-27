import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("📋 Association Rule Mining")
    st.markdown("Discovering which services & meal plans are chosen together.")
    st.markdown("---")

    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder

        svc_cols = [c for c in df.columns if c.startswith("interest_") or c.startswith("meal_")]
        transactions = []
        for _, row in df[svc_cols].iterrows():
            t = [col.replace("interest_","").replace("meal_","").replace("_"," ")
                 for col in svc_cols if row[col]=="Yes"]
            if t:
                transactions.append(t)

        te = TransactionEncoder()
        te_arr = te.fit_transform(transactions)
        df_te = pd.DataFrame(te_arr, columns=te.columns_)

        col1, col2 = st.columns(2)
        min_sup = col1.slider("Min Support", 0.05, 0.5, 0.15, 0.01)
        min_conf = col2.slider("Min Confidence", 0.1, 0.9, 0.4, 0.05)

        frequent = apriori(df_te, min_support=min_sup, use_colnames=True)
        if len(frequent) == 0:
            st.warning("No frequent itemsets found. Try lowering min support.")
            return

        rules = association_rules(frequent, metric="confidence", min_threshold=min_conf)
        rules = rules.sort_values("lift", ascending=False)
        rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
        rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))

        c1,c2,c3 = st.columns(3)
        c1.metric("Frequent Itemsets", len(frequent))
        c2.metric("Rules Generated", len(rules))
        c3.metric("Max Lift", f"{rules['lift'].max():.2f}" if len(rules) else "N/A")

        st.subheader("Top Association Rules")
        st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]]
                     .head(20).style.background_gradient(subset=["lift"], cmap="YlGn"),
                     use_container_width=True)

        st.subheader("Confidence vs Lift Scatter")
        fig = px.scatter(rules.head(50), x="confidence", y="lift",
                         size="support", color="lift",
                         hover_data=["antecedents","consequents"],
                         color_continuous_scale="YlGn",
                         title="Confidence vs Lift (bubble size = support)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Rules by Support")
        top_rules = rules.head(15).copy()
        top_rules["rule"] = top_rules["antecedents"] + " → " + top_rules["consequents"]
        fig = px.bar(top_rules, x="support", y="rule", orientation="h",
                     color="confidence", color_continuous_scale="Blues",
                     title="Top 15 Rules by Support")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    except ImportError:
        st.error("mlxtend package not available. This page requires mlxtend to be installed.")
        st.info("On Streamlit Cloud this installs automatically from requirements.txt.")
        st.subheader("Service Co-occurrence (Manual Calculation)")
        svc_cols = [c for c in df.columns if c.startswith("interest_")]
        labels = [c.replace("interest_","").replace("_"," ") for c in svc_cols]
        matrix = np.zeros((len(svc_cols), len(svc_cols)))
        for i, c1 in enumerate(svc_cols):
            for j, c2 in enumerate(svc_cols):
                if i != j:
                    matrix[i][j] = ((df[c1]=="Yes") & (df[c2]=="Yes")).sum() / len(df) * 100
        fig = px.imshow(matrix, x=labels, y=labels,
                        color_continuous_scale="YlGn",
                        text_auto=".0f",
                        title="Service Co-occurrence % (manual fallback)")
        st.plotly_chart(fig, use_container_width=True)
