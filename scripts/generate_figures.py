"""
generate_figures.py

Génère l'ensemble des visualisations du projet à partir des données nettoyées
et des KPI calculés. Les figures sont sauvegardées au format PNG dans
outputs/figures/.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

PROCESSED_DIR = "data/processed"
FIGURES_DIR = "outputs/figures"

plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 10
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

COLOR_PRIMARY = "#1f4e79"
COLOR_SECONDARY = "#c0504d"
COLOR_PALETTE = ["#1f4e79", "#2e75b6", "#9dc3e6", "#c0504d", "#e0a458", "#76a08a"]


def load_data():
    assets = pd.read_csv(f"{PROCESSED_DIR}/assets_clean.csv")
    incidents = pd.read_csv(f"{PROCESSED_DIR}/incidents_clean.csv", parse_dates=["start_time", "end_time"])
    maintenance = pd.read_csv(f"{PROCESSED_DIR}/maintenance_clean.csv", parse_dates=["intervention_date"])
    criticality = pd.read_csv(f"{PROCESSED_DIR}/asset_criticality_scores.csv")
    return assets, incidents, maintenance, criticality


def save_fig(fig, name):
    path = f"{FIGURES_DIR}/{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure sauvegardée : {path}")


def fig_incidents_by_asset_type(incidents, assets):
    df = incidents.merge(assets[["asset_id", "asset_type"]], on="asset_id", how="left")
    counts = df["asset_type"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(counts.index, counts.values, color=COLOR_PRIMARY)
    ax.set_xlabel("Nombre d'incidents")
    ax.set_title("Incidents par type d'équipement")
    save_fig(fig, "01_incidents_par_type_equipement")


def fig_incidents_by_month(incidents):
    df = incidents.dropna(subset=["start_time"]).copy()
    df["month"] = df["start_time"].dt.to_period("M").astype(str)
    counts = df.groupby("month").size()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(counts.index, counts.values, marker="o", color=COLOR_PRIMARY)
    ax.set_xlabel("Mois")
    ax.set_ylabel("Nombre d'incidents")
    ax.set_title("Évolution mensuelle des incidents")
    ax.tick_params(axis="x", rotation=45)
    save_fig(fig, "02_incidents_par_mois")


def fig_top10_critical_assets(criticality):
    top10 = criticality.sort_values("criticality_score", ascending=False).head(10)
    top10 = top10.sort_values("criticality_score")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top10["asset_id"], top10["criticality_score"], color=COLOR_SECONDARY)
    ax.set_xlabel("Score de criticité (0-100)")
    ax.set_title("Top 10 des équipements les plus critiques")
    save_fig(fig, "03_top10_equipements_critiques")


def fig_availability_by_asset_type(criticality, assets):
    df = criticality.copy()
    avg_availability = df.groupby("asset_type")["estimated_availability"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(avg_availability.index, avg_availability.values, color=COLOR_PALETTE[1])
    ax.set_xlabel("Disponibilité estimée moyenne (%)")
    ax.set_title("Disponibilité moyenne par type d'équipement")
    ax.set_xlim(left=min(95, avg_availability.min() - 1))
    save_fig(fig, "04_disponibilite_par_type_equipement")


def fig_preventive_vs_corrective(maintenance):
    counts = maintenance["maintenance_type"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=COLOR_PALETTE,
        startangle=90,
    )
    ax.set_title("Répartition des types de maintenance")
    save_fig(fig, "05_repartition_maintenance")


def fig_delay_by_line(incidents, assets):
    df = incidents.merge(assets[["asset_id", "line"]], on="asset_id", how="left")
    delay_by_line = df.groupby("line")["delay_minutes"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(delay_by_line.index, delay_by_line.values, color=COLOR_PRIMARY)
    ax.set_xlabel("Retard total (minutes)")
    ax.set_title("Retard total généré par ligne")
    save_fig(fig, "06_retard_total_par_ligne")


def fig_criticality_score_distribution(criticality):
    df = criticality.sort_values("criticality_score", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors_map = {"Low": COLOR_PALETTE[2], "Medium": COLOR_PALETTE[1], "High": COLOR_PALETTE[4], "Critical": COLOR_SECONDARY}
    bar_colors = df["priority_level"].map(colors_map)
    ax.bar(range(len(df)), df["criticality_score"], color=bar_colors, width=1.0)
    ax.set_xlabel("Équipements (triés par score décroissant)")
    ax.set_ylabel("Score de criticité")
    ax.set_title("Score de criticité par équipement")
    ax.set_xticks([])

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors_map.values()]
    ax.legend(handles, colors_map.keys(), title="Priorité", loc="upper right")
    save_fig(fig, "07_score_criticite_par_equipement")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    assets, incidents, maintenance, criticality = load_data()

    fig_incidents_by_asset_type(incidents, assets)
    fig_incidents_by_month(incidents)
    fig_top10_critical_assets(criticality)
    fig_availability_by_asset_type(criticality, assets)
    fig_preventive_vs_corrective(maintenance)
    fig_delay_by_line(incidents, assets)
    fig_criticality_score_distribution(criticality)

    print("\nToutes les figures ont été générées dans outputs/figures/.")


if __name__ == "__main__":
    main()
