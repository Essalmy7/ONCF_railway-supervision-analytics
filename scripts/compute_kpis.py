"""
compute_kpis.py

Calcule l'ensemble des indicateurs de performance (KPI) du système de
supervision ferroviaire à partir des données nettoyées dans data/processed/.

Quatre familles de KPI sont produites :
    - KPI globaux
    - KPI de fiabilité
    - KPI de maintenance
    - KPI opérationnels

Le script calcule également le score de criticité par équipement et
sauvegarde le fichier data/processed/asset_criticality_scores.csv.

Tous les KPI agrégés sont enregistrés dans outputs/reports/kpi_summary.csv
et un sous-ensemble dans des fichiers détaillés pour faciliter leur usage
dans le notebook et le dashboard.
"""

import os

import numpy as np
import pandas as pd

PROCESSED_DIR = "data/processed"
REPORTS_DIR = "outputs/reports"

PERIOD_DAYS = 365  # période de référence de la simulation (environ 12 mois)


def log_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_data():
    assets = pd.read_csv(f"{PROCESSED_DIR}/assets_clean.csv")
    incidents = pd.read_csv(f"{PROCESSED_DIR}/incidents_clean.csv", parse_dates=["start_time", "end_time"])
    maintenance = pd.read_csv(f"{PROCESSED_DIR}/maintenance_clean.csv", parse_dates=["intervention_date", "next_planned_check"])
    return assets, incidents, maintenance


# ---------------------------------------------------------------------------
# KPI globaux
# ---------------------------------------------------------------------------

def compute_global_kpis(assets, incidents, maintenance) -> dict:
    log_section("KPI globaux")

    total_assets = len(assets)
    total_incidents = len(incidents)
    total_maintenance = len(maintenance)

    critical_incidents_rate = round(
        (incidents["severity"] == "Critical").mean() * 100, 2
    )

    total_delay = round(incidents["delay_minutes"].sum(), 1)
    total_affected_trains = int(incidents["affected_trains"].sum())

    kpis = {
        "total_assets": total_assets,
        "total_incidents": total_incidents,
        "total_maintenance_interventions": total_maintenance,
        "critical_incidents_rate_pct": critical_incidents_rate,
        "total_delay_minutes": total_delay,
        "total_affected_trains": total_affected_trains,
    }

    for k, v in kpis.items():
        print(f"{k:35s} : {v}")

    return kpis


# ---------------------------------------------------------------------------
# KPI de fiabilité
# ---------------------------------------------------------------------------

def compute_reliability_kpis(assets, incidents) -> dict:
    log_section("KPI de fiabilité")

    incidents_per_asset = incidents.groupby("asset_id").size().rename("incidents_count")
    incidents_per_type = incidents.groupby(
        incidents["asset_id"].map(assets.set_index("asset_id")["asset_type"])
    ).size().rename("incidents_count_by_type")

    avg_incident_duration = round(incidents["duration_minutes"].mean(skipna=True), 1)

    # MTTR estimé : durée moyenne des incidents résolus (proxy du temps moyen de réparation)
    mttr_estimated = round(incidents["duration_minutes"].mean(skipna=True), 1)

    # Disponibilité estimée par équipement
    downtime_per_asset = incidents.groupby("asset_id")["duration_minutes"].sum(min_count=1).fillna(0)
    availability_per_asset = (1 - (downtime_per_asset / (PERIOD_DAYS * 24 * 60))) * 100
    availability_per_asset = availability_per_asset.clip(lower=0, upper=100).round(2)
    availability_per_asset = availability_per_asset.rename("estimated_availability_pct")

    print(f"Durée moyenne d'incident (minutes)  : {avg_incident_duration}")
    print(f"MTTR estimé (minutes)               : {mttr_estimated}")
    print(f"Disponibilité moyenne (%)           : {round(availability_per_asset.mean(), 2)}")

    return {
        "incidents_per_asset": incidents_per_asset,
        "incidents_per_type": incidents_per_type,
        "avg_incident_duration": avg_incident_duration,
        "mttr_estimated": mttr_estimated,
        "availability_per_asset": availability_per_asset,
        "downtime_per_asset": downtime_per_asset,
    }


# ---------------------------------------------------------------------------
# KPI de maintenance
# ---------------------------------------------------------------------------

def compute_maintenance_kpis(maintenance) -> dict:
    log_section("KPI de maintenance")

    n_preventive = int((maintenance["maintenance_type"] == "Préventive").sum())
    n_corrective = int((maintenance["maintenance_type"] == "Corrective").sum())
    ratio_preventive_corrective = (
        round(n_preventive / n_corrective, 2) if n_corrective > 0 else np.nan
    )

    avg_duration = round(maintenance["duration_minutes"].mean(), 1)

    resolution_rate = round(
        (maintenance["result"] == "Résolu").mean() * 100, 2
    )

    print(f"Interventions préventives          : {n_preventive}")
    print(f"Interventions correctives          : {n_corrective}")
    print(f"Ratio préventif / correctif        : {ratio_preventive_corrective}")
    print(f"Durée moyenne d'intervention (min) : {avg_duration}")
    print(f"Taux de résolution (%)             : {resolution_rate}")

    return {
        "n_preventive": n_preventive,
        "n_corrective": n_corrective,
        "ratio_preventive_corrective": ratio_preventive_corrective,
        "avg_maintenance_duration": avg_duration,
        "resolution_rate_pct": resolution_rate,
    }


# ---------------------------------------------------------------------------
# KPI opérationnels
# ---------------------------------------------------------------------------

def compute_operational_kpis(assets, incidents) -> dict:
    log_section("KPI opérationnels")

    avg_delay_per_incident = round(incidents["delay_minutes"].mean(), 1)

    incidents_with_type = incidents.merge(
        assets[["asset_id", "asset_type", "station", "line", "zone"]], on="asset_id", how="left"
    )

    trains_impacted_by_type = (
        incidents_with_type.groupby("asset_type")["affected_trains"].sum().sort_values(ascending=False)
    )

    top10_assets_by_delay = (
        incidents_with_type.groupby("asset_id")["delay_minutes"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    top_zones_critical = (
        incidents_with_type[incidents_with_type["severity"].isin(["High", "Critical"])]
        .groupby("zone")
        .size()
        .sort_values(ascending=False)
    )

    delay_by_line = incidents_with_type.groupby("line")["delay_minutes"].sum().sort_values(ascending=False)

    print(f"Retard moyen par incident (minutes) : {avg_delay_per_incident}")
    print("\nTrains impactés par type d'équipement :")
    print(trains_impacted_by_type)
    print("\nTop zones critiques (incidents High/Critical) :")
    print(top_zones_critical)

    return {
        "avg_delay_per_incident": avg_delay_per_incident,
        "trains_impacted_by_type": trains_impacted_by_type,
        "top10_assets_by_delay": top10_assets_by_delay,
        "top_zones_critical": top_zones_critical,
        "delay_by_line": delay_by_line,
    }


# ---------------------------------------------------------------------------
# Score de criticité
# ---------------------------------------------------------------------------

def normalize(series: pd.Series) -> pd.Series:
    """Normalisation min-max bornée entre 0 et 1. Gère le cas d'une série constante."""
    s_min, s_max = series.min(), series.max()
    if s_max - s_min == 0:
        return pd.Series(0, index=series.index)
    return (series - s_min) / (s_max - s_min)


def compute_criticality_scores(assets, incidents, maintenance, reliability_kpis) -> pd.DataFrame:
    log_section("Calcul du score de criticité par équipement")

    incidents_count = reliability_kpis["incidents_per_asset"]
    downtime = reliability_kpis["downtime_per_asset"]
    availability = reliability_kpis["availability_per_asset"]

    delay_per_asset = incidents.groupby("asset_id")["delay_minutes"].sum(min_count=1).fillna(0)

    criticality_level_map = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}

    df = assets[["asset_id", "asset_type", "station", "line", "criticality_level"]].copy()
    df = df.set_index("asset_id")

    df["incidents_count"] = incidents_count.reindex(df.index).fillna(0).astype(int)
    df["total_downtime_minutes"] = downtime.reindex(df.index).fillna(0).round(1)
    df["total_delay_minutes"] = delay_per_asset.reindex(df.index).fillna(0).round(1)
    df["estimated_availability"] = availability.reindex(df.index).fillna(100).round(2)
    df["criticality_level_numeric"] = df["criticality_level"].map(criticality_level_map)

    # Normalisation des composantes du score
    incidents_norm = normalize(df["incidents_count"])
    downtime_norm = normalize(df["total_downtime_minutes"])
    delay_norm = normalize(df["total_delay_minutes"])
    level_norm = normalize(df["criticality_level_numeric"])

    df["criticality_score"] = (
        0.35 * incidents_norm
        + 0.30 * downtime_norm
        + 0.20 * delay_norm
        + 0.15 * level_norm
    ) * 100
    df["criticality_score"] = df["criticality_score"].round(2)

    # Attribution du niveau de priorité par quartiles du score
    quantiles = df["criticality_score"].quantile([0.25, 0.5, 0.75]).values

    def assign_priority(score):
        if score <= quantiles[0]:
            return "Low"
        elif score <= quantiles[1]:
            return "Medium"
        elif score <= quantiles[2]:
            return "High"
        else:
            return "Critical"

    df["priority_level"] = df["criticality_score"].apply(assign_priority)

    df = df.reset_index()
    df = df.drop(columns=["criticality_level_numeric"])
    df = df.sort_values("criticality_score", ascending=False).reset_index(drop=True)

    final_columns = [
        "asset_id",
        "asset_type",
        "station",
        "line",
        "criticality_level",
        "incidents_count",
        "total_downtime_minutes",
        "total_delay_minutes",
        "estimated_availability",
        "criticality_score",
        "priority_level",
    ]
    df = df[final_columns]

    print(f"Score de criticité calculé pour {len(df)} équipements.")
    print("\nRépartition des niveaux de priorité :")
    print(df["priority_level"].value_counts())
    print("\nTop 10 équipements les plus critiques :")
    print(df.head(10)[["asset_id", "asset_type", "station", "criticality_score", "priority_level"]])

    return df


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    assets, incidents, maintenance = load_data()

    global_kpis = compute_global_kpis(assets, incidents, maintenance)
    reliability_kpis = compute_reliability_kpis(assets, incidents)
    maintenance_kpis = compute_maintenance_kpis(maintenance)
    operational_kpis = compute_operational_kpis(assets, incidents)

    criticality_df = compute_criticality_scores(assets, incidents, maintenance, reliability_kpis)
    criticality_df.to_csv(f"{PROCESSED_DIR}/asset_criticality_scores.csv", index=False)

    # Sauvegarde d'un résumé global des KPI scalaires
    summary = {
        **global_kpis,
        "avg_incident_duration_minutes": reliability_kpis["avg_incident_duration"],
        "mttr_estimated_minutes": reliability_kpis["mttr_estimated"],
        "avg_estimated_availability_pct": round(reliability_kpis["availability_per_asset"].mean(), 2),
        **maintenance_kpis,
        "avg_delay_per_incident_minutes": operational_kpis["avg_delay_per_incident"],
    }
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(f"{REPORTS_DIR}/kpi_summary.csv", index=False)

    # Sauvegarde de quelques tableaux détaillés utiles pour le notebook / dashboard
    reliability_kpis["incidents_per_asset"].to_csv(f"{REPORTS_DIR}/incidents_per_asset.csv")
    operational_kpis["trains_impacted_by_type"].to_csv(f"{REPORTS_DIR}/trains_impacted_by_type.csv")
    operational_kpis["delay_by_line"].to_csv(f"{REPORTS_DIR}/delay_by_line.csv")
    operational_kpis["top_zones_critical"].to_csv(f"{REPORTS_DIR}/top_zones_critical.csv")

    log_section("Terminé")
    print(f"Résumé des KPI sauvegardé dans {REPORTS_DIR}/kpi_summary.csv")
    print(f"Scores de criticité sauvegardés dans {PROCESSED_DIR}/asset_criticality_scores.csv")


if __name__ == "__main__":
    main()
