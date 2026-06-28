import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def preprocess(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    scaler = StandardScaler()
    return pd.DataFrame(scaler.fit_transform(df[features]), columns=features)


def find_optimal_k(df_scaled: pd.DataFrame, k_range: range = range(2, 10)) -> int:
    scores = {
        k: silhouette_score(df_scaled, KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(df_scaled))
        for k in k_range
    }
    return max(scores, key=scores.get)


def fit_kmeans(df_scaled: pd.DataFrame, n_clusters: int) -> tuple[KMeans, pd.Series]:
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(df_scaled)
    return model, pd.Series(labels, name="cluster")
