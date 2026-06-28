import pandas as pd


def get_cluster_profile(df: pd.DataFrame, cluster_col: str = "cluster") -> pd.DataFrame:
    return df.groupby(cluster_col).mean(numeric_only=True)


def recommend_for_cluster(cluster_id: int, profiles: pd.DataFrame) -> dict:
    profile = profiles.loc[cluster_id].to_dict()
    recommendations = []

    if profile.get("MonthlyCharges", 0) > profiles["MonthlyCharges"].median():
        recommendations.append("Ofrecer descuento de fidelización o plan premium con beneficios adicionales.")
    else:
        recommendations.append("Proponer upgrade a plan superior con prueba gratuita de 30 días.")

    if profile.get("tenure", 0) < 12:
        recommendations.append("Cliente nuevo: asignar gestor de cuenta personal los primeros 3 meses.")

    if profile.get("Churn_encoded", 0) > 0.3:
        recommendations.append("Alto riesgo de fuga: activar campaña de retención proactiva.")

    return {"cluster": cluster_id, "profile": profile, "recommendations": recommendations}
