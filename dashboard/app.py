"""
dashboard/app.py

Dashboard Streamlit de supervision ferroviaire et de maintenance des
équipements critiques.

Lancement :
    streamlit run dashboard/app.py

Le dashboard s'appuie exclusivement sur les fichiers nettoyés et les KPI déjà
calculés dans data/processed/. Il ne réalise aucun calcul lourd : il filtre,
agrège et affiche.
"""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

st.set_page_config(
    page_title="Supervision ferroviaire - Équipements critiques",
    page_icon="🚆",
    layout="wide",
)


@st.cache_data
def load_data():
    assets = pd.read_csv(PROCESSED_DIR / "assets_clean.csv")
    incidents = pd.read_csv(
        PROCESSED_DIR / "incidents_clean.csv", parse_dates=["start_time", "end_time"]
    )
    maintenance = pd.read_csv(
        PROCESSED_DIR / "maintenance_clean.csv", parse_dates=["intervention_date"]
    )
    criticality = pd.read_csv(PROCESSED_DIR / "asset_criticality_scores.csv")

    risk_path = PROCESSED_DIR / "asset_risk_predictions.csv"
    risk = pd.read_csv(risk_path) if os.path.exists(risk_path) else None

    return assets, incidents, maintenance, criticality, risk


def main():
    st.title("Supervision ferroviaire et maintenance des équipements critiques")
   
    assets, incidents, maintenance, criticality, risk = load_data()

    # -----------------------------------------------------------------
    # Filtres dans la barre latérale
    # -----------------------------------------------------------------
    st.sidebar.header("Filtres")

    lines = sorted(assets["line"].dropna().unique())
    selected_lines = st.sidebar.multiselect("Ligne", lines, default=lines)

    stations = sorted(assets["station"].dropna().unique())
    selected_stations = st.sidebar.multiselect("Station", stations, default=stations)

    asset_types = sorted(assets["asset_type"].dropna().unique())
    selected_types = st.sidebar.multiselect("Type d'équipement", asset_types, default=asset_types)

    filtered_assets = assets[
        assets["line"].isin(selected_lines)
        & assets["station"].isin(selected_stations)
        & assets["asset_type"].isin(selected_types)
    ]

    filtered_asset_ids = set(filtered_assets["asset_id"])

    filtered_incidents = incidents[incidents["asset_id"].isin(filtered_asset_ids)]
    filtered_maintenance = maintenance[maintenance["asset_id"].isin(filtered_asset_ids)]
    filtered_criticality = criticality[criticality["asset_id"].isin(filtered_asset_ids)]

    if filtered_assets.empty:
        st.warning("Aucun équipement ne correspond aux filtres sélectionnés.")
        return

    # -----------------------------------------------------------------
    # KPI cards
    # -----------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Nombre d'incidents", len(filtered_incidents))

    with col2:
        total_delay = filtered_incidents["delay_minutes"].sum()
        st.metric("Retard total (minutes)", f"{total_delay:,.0f}")

    with col3:
        avg_availability = filtered_criticality["estimated_availability"].mean()
        st.metric("Disponibilité moyenne", f"{avg_availability:.2f} %" if pd.notna(avg_availability) else "N/A")

    with col4:
        n_critical = (filtered_criticality["priority_level"] == "Critical").sum()
        st.metric("Équipements critiques", n_critical)

    st.divider()

    # -----------------------------------------------------------------
    # Graphiques - première ligne
    # -----------------------------------------------------------------
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Incidents par type d'équipement")
        df_inc_type = filtered_incidents.merge(
            assets[["asset_id", "asset_type"]], on="asset_id", how="left"
        )
        counts = df_inc_type["asset_type"].value_counts().reset_index()
        counts.columns = ["asset_type", "count"]
        fig = px.bar(
            counts,
            x="count",
            y="asset_type",
            orientation="h",
            labels={"count": "Nombre d'incidents", "asset_type": "Type d'équipement"},
            color_discrete_sequence=["#1f4e79"],
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Évolution mensuelle des incidents")
        df_month = filtered_incidents.dropna(subset=["start_time"]).copy()
        if not df_month.empty:
            df_month["month"] = df_month["start_time"].dt.to_period("M").astype(str)
            month_counts = df_month.groupby("month").size().reset_index(name="count")
            fig = px.line(
                month_counts,
                x="month",
                y="count",
                markers=True,
                labels={"month": "Mois", "count": "Nombre d'incidents"},
                color_discrete_sequence=["#1f4e79"],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucun incident sur la sélection actuelle.")

    # -----------------------------------------------------------------
    # Tableau des équipements critiques
    # -----------------------------------------------------------------
    st.subheader("Équipements les plus critiques")
    top_critical = filtered_criticality.sort_values("criticality_score", ascending=False).head(15)
    st.dataframe(
        top_critical[
            [
                "asset_id",
                "asset_type",
                "station",
                "line",
                "incidents_count",
                "total_downtime_minutes",
                "total_delay_minutes",
                "estimated_availability",
                "criticality_score",
                "priority_level",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # -----------------------------------------------------------------
    # Graphiques - deuxième ligne
    # -----------------------------------------------------------------
    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Maintenance préventive vs corrective")
        maint_counts = filtered_maintenance["maintenance_type"].value_counts().reset_index()
        maint_counts.columns = ["maintenance_type", "count"]
        fig = px.pie(
            maint_counts,
            names="maintenance_type",
            values="count",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right2:
        st.subheader("Retard total par ligne")
        df_line = filtered_incidents.merge(
            assets[["asset_id", "line"]], on="asset_id", how="left"
        )
        delay_by_line = df_line.groupby("line")["delay_minutes"].sum().reset_index()
        delay_by_line = delay_by_line.sort_values("delay_minutes", ascending=True)
        fig = px.bar(
            delay_by_line,
            x="delay_minutes",
            y="line",
            orientation="h",
            labels={"delay_minutes": "Retard total (minutes)", "line": "Ligne"},
            color_discrete_sequence=["#c0504d"],
        )
        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------------------
    # Section optionnelle : prévention des incidents (si disponible)
    # -----------------------------------------------------------------
    if risk is not None:
        st.divider()
        st.subheader("Prévention des incidents - risque prédit par équipement")
        filtered_risk = risk[risk["asset_id"].isin(filtered_asset_ids)]
        filtered_risk = filtered_risk.sort_values("predicted_risk_probability", ascending=False).head(15)
        st.dataframe(
            filtered_risk[
                [
                    "asset_id",
                    "asset_type",
                    "criticality_level",
                    "past_incidents_count",
                    "predicted_risk_probability",
                    "predicted_risk_category",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Probabilité estimée par un modèle de régression logistique entraîné sur "
            "l'historique des incidents et des logs de supervision. À usage indicatif "
            "uniquement, dans une logique d'aide à la priorisation."
        )

    st.divider()


if __name__ == "__main__":
    main()
