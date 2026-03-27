import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def show():
    df = pd.read_csv("survey_data.csv")
    st.title("📈 Regression — Predicting Customer Budget")
    st.markdown("Predicting monthly spending budget using demographic & behavioral features.")
    st.markdown("---")

    target = "monthly_budget_inr"
    drop_cols = [target, "signup_intent"]
    drop_cols += [c for c in ["PC1","PC2","Cluster"] if c in df.columns]
    X_raw = df.drop(columns=drop_cols)
    y = df[target]

    X_enc = X_raw.copy()
    le = LabelEncoder()
    for col in X_enc.select_dtypes("object").columns:
        X_enc[col] = le.fit_transform(X_enc[col].astype(str))
    X_enc = X_enc.fillna(X_enc.median())

    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y, test_size=0.25, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2": r2_score(y_test, y_pred)
        }

    # Metrics table
    st.subheader("Model Comparison")
    metrics_df = pd.DataFrame([{
        "Model": k, "MAE (₹)": f"₹{v['MAE']:.0f}",
        "RMSE (₹)": f"₹{v['RMSE']:.0f}", "R²": f"{v['R2']:.3f}"
    } for k,v in results.items()])
    st.dataframe(metrics_df, use_container_width=True)

    best_name = max(results, key=lambda k: results[k]["R2"])
    st.success(f"Best model: **{best_name}** — R²: {results[best_name]['R2']:.3f}, MAE: ₹{results[best_name]['MAE']:.0f}")

    best = results[best_name]
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"Actual vs Predicted ({best_name})")
        plot_df = pd.DataFrame({"Actual": y_test.values, "Predicted": best["y_pred"]})
        fig = px.scatter(plot_df, x="Actual", y="Predicted",
                         opacity=0.5, color_discrete_sequence=["#2ecc71"],
                         title="Actual vs Predicted Budget")
        max_val = max(plot_df["Actual"].max(), plot_df["Predicted"].max())
        fig.add_trace(go.Scatter(x=[0,max_val], y=[0,max_val],
                                  mode="lines", line=dict(dash="dash", color="red"),
                                  name="Perfect Prediction"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Residuals Distribution")
        residuals = y_test.values - best["y_pred"]
        fig = px.histogram(x=residuals, nbins=40,
                           color_discrete_sequence=["#e74c3c"],
                           title="Residuals (Actual − Predicted)")
        fig.add_vline(x=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig, use_container_width=True)

    # Cross validation
    st.subheader("Cross-Validation R² Scores (5-Fold)")
    cv_results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_enc, y, cv=5, scoring="r2")
        cv_results[name] = scores

    cv_df = pd.DataFrame(cv_results)
    fig = px.box(cv_df, title="5-Fold CV R² by Model",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance from GB
    gb = results["Gradient Boosting"]["model"]
    fi = pd.DataFrame({"Feature": X_enc.columns, "Importance": gb.feature_importances_})
    fi = fi.sort_values("Importance", ascending=False).head(15)
    fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Oranges",
                 title="Top 15 Budget Predictors (Gradient Boosting)")
    fig.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
