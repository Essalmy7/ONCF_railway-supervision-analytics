"""
predict_incident_risk.py

Module de machine learning simple destiné à la prévention des incidents.

Objectif :
    Estimer, pour chaque équipement, une probabilité de connaître un incident
    de sévérité élevée (High ou Critical) au cours de la période d'analyse,
    à partir de caractéristiques descriptives de l'équipement et de son
    historique de supervision.

Choix de modélisation :
    Le problème est volontairement traité avec un modèle simple et
    interprétable (régression logistique), cohérent avec un objectif de
    prévention et d'aide à la décision plutôt que de prédiction en temps réel.
    Ce choix favorise la lisibilité des résultats pour un public non
    spécialiste du machine learning, ce qui est important dans un contexte
    de supervision industrielle où la traçabilité des décisions compte autant
    que la performance brute du modèle.

Sortie :
    data/processed/asset_risk_predictions.csv contenant, pour chaque
    équipement, la probabilité prédite de connaître un incident grave ainsi
    qu'une catégorie de risque (Faible, Modéré, Élevé).
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = "data/processed"
REPORTS_DIR = "outputs/reports"
RANDOM_STATE = 42


def log_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def build_feature_table() -> pd.DataFrame:
    """Construit une table de caractéristiques par équipement, à partir des
    données nettoyées et des KPI déjà calculés."""

    assets = pd.read_csv(f"{PROCESSED_DIR}/assets_clean.csv")
    incidents = pd.read_csv(
        f"{PROCESSED_DIR}/incidents_clean.csv", parse_dates=["start_time", "end_time"]
    )
    maintenance = pd.read_csv(
        f"{PROCESSED_DIR}/maintenance_clean.csv", parse_dates=["intervention_date"]
    )
    supervision = pd.read_csv(
        f"{PROCESSED_DIR}/supervision_logs_clean.csv", parse_dates=["timestamp"]
    )

    df = assets[
        ["asset_id", "asset_type", "criticality_level", "asset_age_years"]
    ].copy()

    # Cible : l'équipement a-t-il connu au moins un incident High/Critical ?
    severe_incidents = incidents[incidents["severity"].isin(["High", "Critical"])]
    target_assets = set(severe_incidents["asset_id"])
    df["target_high_risk"] = df["asset_id"].isin(target_assets).astype(int)

    # Caractéristique : nombre total d'incidents passés (hors sévérité)
    incidents_count = incidents.groupby("asset_id").size()
    df["past_incidents_count"] = df["asset_id"].map(incidents_count).fillna(0)

    # Caractéristique : nombre d'interventions correctives passées
    corrective_count = (
        maintenance[maintenance["maintenance_type"] == "Corrective"]
        .groupby("asset_id")
        .size()
    )
    df["past_corrective_count"] = df["asset_id"].map(corrective_count).fillna(0)

    # Caractéristiques issues des logs de supervision : moyenne de température,
    # qualité de signal moyenne, proportion de logs en alarme
    supervision_agg = supervision.groupby("asset_id").agg(
        avg_temperature=("temperature", "mean"),
        avg_signal_quality=("signal_quality", "mean"),
        avg_response_time=("response_time_ms", "mean"),
        alarm_rate=("alarm_flag", "mean"),
    )
    df = df.merge(supervision_agg, on="asset_id", how="left")

    # Imputation simple des valeurs manquantes (équipements sans log)
    for col in ["avg_temperature", "avg_signal_quality", "avg_response_time", "alarm_rate"]:
        df[col] = df[col].fillna(df[col].median())

    # Encodage du niveau de criticité déclaré comme variable ordinale
    criticality_map = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
    df["criticality_level_numeric"] = df["criticality_level"].map(criticality_map)

    return df


def train_and_predict(df: pd.DataFrame) -> pd.DataFrame:
    log_section("Entraînement du modèle de prévention des incidents")

    feature_columns = [
        "past_incidents_count",
        "past_corrective_count",
        "avg_temperature",
        "avg_signal_quality",
        "avg_response_time",
        "alarm_rate",
        "asset_age_years",
        "criticality_level_numeric",
    ]

    # Encodage one-hot simple du type d'équipement
    asset_type_dummies = pd.get_dummies(df["asset_type"], prefix="type")
    X = pd.concat([df[feature_columns], asset_type_dummies], axis=1)
    y = df["target_high_risk"]

    print(f"Nombre d'équipements : {len(df)}")
    print(f"Proportion de la classe positive (incident grave) : {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba_test = model.predict_proba(X_test_scaled)[:, 1]

    print("\nRapport de classification (jeu de test) :")
    print(classification_report(y_test, y_pred, target_names=["Risque faible", "Risque élevé"]))

    try:
        auc = roc_auc_score(y_test, y_proba_test)
        print(f"AUC-ROC sur le jeu de test : {auc:.3f}")
    except ValueError:
        print("AUC-ROC non calculable (une seule classe présente dans le jeu de test).")

    # Prédiction finale sur l'ensemble des équipements (réentraînement complet)
    X_scaled_full = scaler.fit_transform(X)
    model_full = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model_full.fit(X_scaled_full, y)

    df["predicted_risk_probability"] = model_full.predict_proba(X_scaled_full)[:, 1].round(3)

    def risk_category(p):
        if p < 0.33:
            return "Faible"
        elif p < 0.66:
            return "Modéré"
        else:
            return "Élevé"

    df["predicted_risk_category"] = df["predicted_risk_probability"].apply(risk_category)

    # Importance des variables (coefficients de la régression logistique)
    coef_df = pd.DataFrame(
        {"feature": X.columns, "coefficient": model_full.coef_[0]}
    ).sort_values("coefficient", ascending=False)

    print("\nVariables les plus associées à un risque élevé (coefficients positifs) :")
    print(coef_df.head(5).to_string(index=False))
    print("\nVariables les plus associées à un risque faible (coefficients négatifs) :")
    print(coef_df.tail(5).to_string(index=False))

    return df, coef_df


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    feature_df = build_feature_table()
    result_df, coef_df = train_and_predict(feature_df)

    output_columns = [
        "asset_id",
        "asset_type",
        "criticality_level",
        "past_incidents_count",
        "past_corrective_count",
        "alarm_rate",
        "predicted_risk_probability",
        "predicted_risk_category",
    ]
    result_df = result_df.sort_values("predicted_risk_probability", ascending=False)
    result_df[output_columns].to_csv(
        f"{PROCESSED_DIR}/asset_risk_predictions.csv", index=False
    )
    coef_df.to_csv(f"{REPORTS_DIR}/risk_model_feature_importance.csv", index=False)

    log_section("Terminé")
    print(f"Prédictions sauvegardées dans {PROCESSED_DIR}/asset_risk_predictions.csv")
    print(f"Importance des variables sauvegardée dans {REPORTS_DIR}/risk_model_feature_importance.csv")


if __name__ == "__main__":
    main()
