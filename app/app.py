import sys
import os
import io
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from src.clustering import build_feature_matrix, find_optimal_k, fit_kmeans, reduce_umap
from src.recommender import get_cluster_profile, score_offers, recommend_for_cluster
from src.llm import stream_segment_narrative, stream_campaign_message

st.set_page_config(page_title="Telco Intelligence", page_icon="📡", layout="wide")
st.title("📡 Telco Intelligence — Customer Segmentation")

# ── Sidebar ───────────────────────────────────────────────────────────────────
uploaded = st.sidebar.file_uploader("Upload customer CSV", type="csv")

if not uploaded:
    st.info("👈 Upload the Telco Customer Churn CSV to get started.")
    st.stop()


# ── Load + cluster (cached — reruns are instant) ──────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_cluster(file_bytes: bytes):
    df = pd.read_csv(io.BytesIO(file_bytes))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    if "Churn" in df.columns:
        df["Churn_bin"] = (df["Churn"] == "Yes").astype(int)

    X = build_feature_matrix(df)
    k = find_optimal_k(X)
    _, labels = fit_kmeans(X, k)
    embedding = reduce_umap(X)

    df["cluster"] = labels
    df["Cluster"] = df["cluster"].apply(lambda c: f"Cluster {c}")
    df["umap_x"] = embedding[:, 0]
    df["umap_y"] = embedding[:, 1]
    return df, int(k), X


with st.spinner("Running K-Means + UMAP… (first run ~20 s)"):
    df, k, X = load_and_cluster(uploaded.read())

profiles = get_cluster_profile(df)


# ── Top metrics ───────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Segments found", k)
if "Churn_bin" in df.columns:
    c3.metric("Overall churn rate", f"{df['Churn_bin'].mean()*100:.1f}%")
c4.metric("Avg monthly charges", f"${df['MonthlyCharges'].mean():.0f}")

st.divider()

# ── UMAP scatter ──────────────────────────────────────────────────────────────
st.subheader("Customer map — UMAP projection")

hover_cols = [c for c in ["customerID", "tenure", "MonthlyCharges", "Churn", "Contract"]
              if c in df.columns]

fig = px.scatter(
    df, x="umap_x", y="umap_y", color="Cluster",
    hover_data=hover_cols,
    color_discrete_sequence=px.colors.qualitative.Bold,
    labels={"umap_x": "", "umap_y": ""},
    height=500,
)
fig.update_traces(marker_size=4, marker_opacity=0.75)
fig.update_layout(
    legend_title_text="Segment",
    xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
    yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=0, r=0, t=10, b=0),
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Cluster profile cards ─────────────────────────────────────────────────────
st.subheader("Segment profiles")

cols = st.columns(k)
for cluster_id in sorted(df["cluster"].unique()):
    with cols[cluster_id]:
        n = int((df["cluster"] == cluster_id).sum())
        p = profiles.loc[cluster_id]
        st.markdown(f"**Cluster {cluster_id}**")
        st.metric("Customers", f"{n:,}")
        st.metric("Avg tenure", f"{p['tenure']:.0f} mo")
        st.metric("Avg monthly", f"${p['MonthlyCharges']:.0f}")
        if "Churn_bin" in p:
            rate = p["Churn_bin"] * 100
            icon = "🔴" if rate > 30 else ("🟡" if rate > 15 else "🟢")
            st.metric("Churn rate", f"{rate:.0f}% {icon}")
        if "Contract" in df.columns:
            top_contract = df[df["cluster"] == cluster_id]["Contract"].mode()[0]
            st.caption(f"Top contract: **{top_contract}**")

st.divider()

# ── Segment selector ──────────────────────────────────────────────────────────
selected = st.selectbox(
    "Select segment to analyse",
    sorted(df["cluster"].unique()),
    format_func=lambda c: f"Cluster {c}  ({int((df['cluster']==c).sum()):,} customers)",
)

profile = profiles.loc[selected].to_dict()
offers = score_offers(selected, df, X, top_n=3)

# ── Offer cards ───────────────────────────────────────────────────────────────
st.subheader("Recommended offers")
st.caption(
    "Ranked by adoption gap: how much more often similar retained customers have this "
    "service vs. this segment."
)

if offers:
    offer_cols = st.columns(len(offers))
    for col, offer in zip(offer_cols, offers):
        with col:
            delta_sign = "+" if offer["delta"] > 0 else ""
            st.markdown(f"#### {offer['name']}")
            st.markdown(f"*{offer['desc']}*")
            st.markdown(f"**Perk:** {offer['perk']}")
            st.markdown(f"**Price delta:** {delta_sign}${offer['delta']}/mo")
            st.progress(min(offer["gap"], 1.0))
            st.caption(
                f"Retained: {offer['retained_rate']*100:.0f}%  ·  "
                f"This segment: {offer['cluster_rate']*100:.0f}%  ·  "
                f"**Gap +{offer['gap']*100:.0f}%**"
            )
else:
    st.info("No strong offer gaps found — customers may already have key services.")

st.divider()

# ── Claude Intelligence ───────────────────────────────────────────────────────
st.subheader("Claude Intelligence")

tab_narrative, tab_campaign = st.tabs(["🧠 Segment narrative", "✉️ Campaign message"])

with tab_narrative:
    st.caption(
        "Claude analyses the segment profile and explains who these customers are, "
        "their churn risk, and why the recommended offers fit them."
    )
    if st.button("Explain this segment", key="btn_narrative"):
        if not offers:
            st.warning("Select a segment with active offers first.")
        else:
            with st.chat_message("assistant"):
                st.write_stream(stream_segment_narrative(selected, profile, offers))

with tab_campaign:
    st.caption(
        "Claude writes a personalised commercial message for this segment, "
        "referencing the specific offers and their value proposition."
    )
    if st.button("Generate campaign message", key="btn_campaign"):
        if not offers:
            st.warning("Select a segment with active offers first.")
        else:
            with st.chat_message("assistant"):
                st.write_stream(stream_campaign_message(selected, profile, offers))
