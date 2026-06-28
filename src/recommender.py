import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

OFFER_CATALOG = [
    {
        "id": "online_security",
        "name": "Online Security Package",
        "desc": "Antivirus + identity protection for all devices",
        "perk": "First 3 months free",
        "feature": "OnlineSecurity",
        "val": "Yes",
        "delta": 10,
    },
    {
        "id": "tech_support",
        "name": "Priority Tech Support",
        "desc": "24/7 dedicated support line, <1 h response time",
        "perk": "Free router check-up included",
        "feature": "TechSupport",
        "val": "Yes",
        "delta": 10,
    },
    {
        "id": "contract_1y",
        "name": "1-Year Price Lock",
        "desc": "Lock in your current monthly rate for 12 months",
        "perk": "10% loyalty discount applied immediately",
        "feature": "Contract",
        "val": "One year",
        "delta": -5,
    },
    {
        "id": "contract_2y",
        "name": "2-Year Price Lock",
        "desc": "Best long-term rate with maximum savings",
        "perk": "15% off + free device insurance for 1 year",
        "feature": "Contract",
        "val": "Two year",
        "delta": -10,
    },
    {
        "id": "streaming",
        "name": "Entertainment Bundle",
        "desc": "Unlimited TV + Movies streaming on all screens",
        "perk": "First month completely free",
        "feature": "StreamingTV",
        "val": "Yes",
        "delta": 15,
    },
    {
        "id": "backup",
        "name": "Online Backup",
        "desc": "Automatic cloud backup for all your files",
        "perk": "100 GB free storage included",
        "feature": "OnlineBackup",
        "val": "Yes",
        "delta": 8,
    },
    {
        "id": "device_protection",
        "name": "Device Protection+",
        "desc": "Insurance + same-day replacement for your devices",
        "perk": "No deductible on your first claim",
        "feature": "DeviceProtection",
        "val": "Yes",
        "delta": 8,
    },
    {
        "id": "paperless",
        "name": "Paperless & AutoPay",
        "desc": "Manage your account online and pay automatically",
        "perk": "$5/month instant discount",
        "feature": "PaperlessBilling",
        "val": "Yes",
        "delta": -5,
    },
]


def get_cluster_profile(df: pd.DataFrame, cluster_col: str = "cluster") -> pd.DataFrame:
    return df.groupby(cluster_col).mean(numeric_only=True)


def score_offers(
    cluster_id: int,
    df: pd.DataFrame,
    X: np.ndarray,
    top_n: int = 3,
    n_similar: int = 300,
) -> list[dict]:
    """
    Collaborative filtering via cosine similarity.

    1. Compute the cluster centroid in feature space.
    2. Find the `n_similar` retained customers (Churn=No) most similar to that centroid.
    3. Score each offer by the gap: (rate among similar retained) - (rate in this cluster).
       A high gap means retained customers have this service but this cluster doesn't — so it's
       a good candidate to recommend as an upgrade/retention offer.
    """
    cluster_mask = (df["cluster"] == cluster_id).values
    has_churn = "Churn" in df.columns
    retained_mask = (df["Churn"] == "No").values if has_churn else ~cluster_mask

    centroid = X[cluster_mask].mean(axis=0, keepdims=True)

    # Pool: retained customers outside this cluster
    other_mask = retained_mask & ~cluster_mask
    X_other = X[other_mask]
    df_other = df[other_mask].reset_index(drop=True)

    sims = cosine_similarity(centroid, X_other)[0]
    k = min(n_similar, len(sims))
    top_idx = np.argsort(sims)[-k:]
    similar_retained = df_other.iloc[top_idx]

    cluster_df = df[cluster_mask]

    scored = []
    for offer in OFFER_CATALOG:
        feat = offer["feature"]
        val = offer["val"]
        if feat not in df.columns:
            continue
        retained_rate = float((similar_retained[feat] == val).mean())
        cluster_rate = float((cluster_df[feat] == val).mean())
        gap = retained_rate - cluster_rate
        scored.append({
            **offer,
            "retained_rate": retained_rate,
            "cluster_rate": cluster_rate,
            "gap": gap,
        })

    scored.sort(key=lambda x: x["gap"], reverse=True)
    return [o for o in scored if o["gap"] > 0.02][:top_n]


def recommend_for_cluster(cluster_id: int, profiles: pd.DataFrame) -> dict:
    """Rule-based fallback — kept for LLM prompt context."""
    profile = profiles.loc[cluster_id].to_dict()
    recs = []
    if profile.get("MonthlyCharges", 0) > profiles["MonthlyCharges"].median():
        recs.append("Ofrecer descuento de fidelización o plan premium con beneficios adicionales.")
    else:
        recs.append("Proponer upgrade a plan superior con prueba gratuita de 30 días.")
    if profile.get("tenure", 0) < 12:
        recs.append("Cliente nuevo: asignar gestor de cuenta personal los primeros 3 meses.")
    if profile.get("Churn_bin", 0) > 0.3:
        recs.append("Alto riesgo de fuga: activar campaña de retención proactiva.")
    return {"cluster": cluster_id, "profile": profile, "recommendations": recs}
