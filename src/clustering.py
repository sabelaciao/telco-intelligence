import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_FEATURES = [
    "Contract", "InternetService", "OnlineSecurity",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "PaymentMethod", "PaperlessBilling",
]


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    num = StandardScaler().fit_transform(df[NUM_FEATURES].fillna(0))
    cat_cols = [c for c in CAT_FEATURES if c in df.columns]
    cat = pd.get_dummies(df[cat_cols].fillna("Unknown"), drop_first=True).astype(float).values
    return np.hstack([num, cat])


def find_optimal_k(X: np.ndarray, k_range: range = range(2, 9)) -> int:
    scores = {
        k: silhouette_score(
            X, KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X)
        )
        for k in k_range
    }
    return max(scores, key=scores.get)


def fit_kmeans(X: np.ndarray, n_clusters: int) -> tuple:
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(X)
    return model, labels


def reduce_umap(X: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    from umap import UMAP
    return UMAP(
        n_components=2, n_neighbors=n_neighbors,
        min_dist=min_dist, random_state=42,
    ).fit_transform(X)
