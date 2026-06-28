import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
from src.clustering import preprocess, find_optimal_k, fit_kmeans
from src.recommender import get_cluster_profile, recommend_for_cluster
from src.llm import generate_message

st.set_page_config(page_title="Telco Intelligence", page_icon="📡", layout="wide")
st.title("📡 Telco Intelligence — Segmentación y Recomendaciones")

uploaded = st.sidebar.file_uploader("Sube el CSV de clientes", type="csv")

FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

if uploaded:
    df = pd.read_csv(uploaded)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=FEATURES)
    df["Churn_encoded"] = (df["Churn"] == "Yes").astype(int) if "Churn" in df.columns else 0

    st.subheader("Vista previa de datos")
    st.dataframe(df.head())

    df_scaled = preprocess(df, FEATURES)
    k = find_optimal_k(df_scaled)
    _, labels = fit_kmeans(df_scaled, k)
    df["cluster"] = labels.values

    st.subheader(f"Clustering completado — {k} segmentos encontrados")
    st.bar_chart(df["cluster"].value_counts().sort_index())

    profiles = get_cluster_profile(df)
    selected = st.selectbox("Selecciona un cluster para ver recomendaciones", sorted(df["cluster"].unique()))
    result = recommend_for_cluster(selected, profiles)

    st.subheader("Recomendaciones")
    for rec in result["recommendations"]:
        st.markdown(f"- {rec}")

    if st.button("Generar mensaje con IA (Claude)"):
        with st.spinner("Generando mensaje..."):
            msg = generate_message(selected, result["profile"], result["recommendations"])
        st.success("Mensaje generado:")
        st.write(msg)
else:
    st.info("Sube un CSV de Kaggle Telco Customer Churn para comenzar.")
