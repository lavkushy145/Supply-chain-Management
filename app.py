"""Streamlit dashboard for exploratory supply chain analysis."""
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from inventory import TARGET, evaluate

st.set_page_config(page_title="Supply Chain Analytics", layout="wide")
st.title("Supply Chain Analytics")
st.caption("Cross-sectional sales estimation and exploratory product segmentation")
page = st.sidebar.radio("Workspace", ["Data upload", "Sales estimation", "Product segmentation"])
uploaded = st.sidebar.file_uploader("Upload a CSV", type="csv")
try:
    data = pd.read_csv(uploaded if uploaded is not None else Path(__file__).with_name("supply_chain_data.csv"))
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to read data: {exc}")
    st.stop()

if page == "Data upload":
    st.subheader("Dataset overview")
    st.write(f"{len(data)} rows · {len(data.columns)} columns")
    st.dataframe(data.head(100))
    st.subheader("Missing values")
    st.dataframe(data.isna().sum().rename("Missing").to_frame())
    st.write("Exact duplicate rows:", int(data.duplicated().sum()))
    st.info("Correct invalid records in the source CSV before model evaluation. The app does not silently impute invalid targets or merge duplicated SKUs.")
elif page == "Sales estimation":
    st.subheader("Leakage-aware model comparison")
    st.info("This is cross-sectional estimation, not future demand forecasting. Product type and price are the only predictors; historical sales and revenue are excluded.")
    st.write("80/20 holdout split; five-fold training-only cross-validation selects the model by MAE. The untouched holdout reports MAE, RMSE and R².")
    if st.button("Run evaluation"):
        try:
            with st.spinner("Training models..."):
                result = evaluate(data)
            st.write("Selected by cross-validation:", result.selected_model)
            st.dataframe(pd.Series(result.cv_mae, name="CV MAE").to_frame())
            st.subheader("Held-out evaluation")
            st.dataframe(pd.DataFrame({
                "Selected model": result.test_metrics,
                "Median baseline": result.baseline_metrics,
            }).T)
            st.caption(f"Training SKUs: {len(result.train_skus)} · Holdout SKUs: {len(result.test_skus)}")
            st.warning("No inventory reorder recommendation is made. A validated demand horizon, lead-time demand and service-level policy are required.")
        except ValueError as exc:
            st.error(str(exc))
else:
    st.subheader("Exploratory product segmentation")
    fields = ["Price", "Availability", "Stock levels"]
    if not set(fields).issubset(data.columns):
        st.error("Required columns: " + ", ".join(fields))
        st.stop()
    numeric = data[fields].apply(pd.to_numeric, errors="coerce").replace([float("inf"), -float("inf")], float("nan"))
    valid = numeric.notna().all(axis=1) & numeric.ge(0).all(axis=1)
    clean = numeric.loc[valid].copy()
    if len(clean) < 3 or len(clean.drop_duplicates()) < 3:
        st.error("At least three distinct valid product records are needed.")
        st.stop()
    st.write(f"Valid records: {len(clean)}; excluded: {int((~valid).sum())}")
    clusters = st.slider("Number of clusters", 2, min(8, len(clean.drop_duplicates())), 3)
    if st.button("Run clustering"):
        clean["Cluster"] = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(clean))
        st.dataframe(clean.groupby("Cluster").agg(["mean", "count"]))
        st.bar_chart(clean["Cluster"].value_counts().sort_index())
        st.caption("Clusters describe product records, not individual customers. No demographic targeting is performed.")
