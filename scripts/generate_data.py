"""
generate_data.py

Génère des données synthétiques mais réalistes simulant un système de
supervision ferroviaire et de maintenance des équipements critiques.

Ce script produit quatre fichiers CSV dans data/raw/ :
    - assets.csv
    - incidents.csv
    - maintenance.csv
    - supervision_logs.csv

Les données sont entièrement synthétiques. Elles sont construites pour
respecter des relations cohérentes : un équipement de criticité élevée a une
probabilité plus forte de connaître des incidents graves et fréquents, et les
dates respectent une chronologie d'environ 12 mois.
"""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration générale
# ---------------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_ASSETS = 120
N_SUPERVISION_LOGS = 1200
N_INCIDENTS = 300
N_MAINTENANCE = 220

START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2025, 12, 31)
PERIOD_DAYS = (END_DATE - START_DATE).days

OUTPUT_DIR = "data/raw"

# ---------------------------------------------------------------------------
# Référentiels métier
# ---------------------------------------------------------------------------

ASSET_TYPES = [
    "Signalisation",
    "Aiguillage",
    "Circuit de voie",
    "Poste électrique",
    "Système de communication",
    "Capteur de présence",
]

STATIONS = [
    "Casablanca Voyageurs",
    "Casa Port",
    "Oasis",
    "Aïn Sebaâ",
    "Mohammedia",
    "Rabat Ville",
    "Kénitra",
    "Salé",
    "Settat",
    "Fès",
    "Meknès",
    "Marrakech",
]

LINES = [
    "Casa-Rabat",
    "Casa-Fès",
    "Casa-Kénitra",
    "Casa-Marrakech",
    "Casa-El Jadida",
]

# Association approximative station -> lignes plausibles, pour garder une
# cohérence géographique minimale entre station et ligne.
STATION_TO_LINES = {
    "Casablanca Voyageurs": ["Casa-Rabat", "Casa-Fès", "Casa-Marrakech", "Casa-El Jadida"],
    "Casa Port": ["Casa-Rabat", "Casa-Kénitra"],
    "Oasis": ["Casa-Marrakech", "Casa-El Jadida"],
    "Aïn Sebaâ": ["Casa-Rabat", "Casa-Fès"],
    "Mohammedia": ["Casa-Rabat", "Casa-Kénitra"],
    "Rabat Ville": ["Casa-Rabat", "Casa-Kénitra"],
    "Kénitra": ["Casa-Kénitra", "Casa-Fès"],
    "Salé": ["Casa-Rabat", "Casa-Kénitra"],
    "Settat": ["Casa-Marrakech"],
    "Fès": ["Casa-Fès"],
    "Meknès": ["Casa-Fès"],
    "Marrakech": ["Casa-Marrakech"],
}

ZONES = ["Nord", "Sud", "Centre", "Est", "Ouest"]

MANUFACTURERS = [
    "Alstom",
    "Siemens",
    "Thales",
    "Hitachi Rail",
    "ALSTOM Maroc",
    "Ansaldo STS",
]

CRITICALITY_LEVELS = ["Low", "Medium", "High", "Critical"]
CRITICALITY_WEIGHTS = [0.25, 0.35, 0.25, 0.15]

NOMINAL_STATUSES = ["En service", "En service partiel", "Hors service"]
NOMINAL_STATUS_WEIGHTS = [0.85, 0.10, 0.05]

INCIDENT_TYPES = [
    "Perte de communication",
    "Défaut alimentation",
    "Signal instable",
    "Blocage aiguillage",
    "Défaut capteur",
    "Surchauffe",
    "Dégradation de signal",
]

SEVERITIES = ["Low", "Medium", "High", "Critical"]

ROOT_CAUSES = [
    "Usure",
    "Défaut électrique",
    "Défaut mécanique",
    "Conditions climatiques",
    "Problème de communication",
    "Maintenance insuffisante",
    "Cause indéterminée",
]

INCIDENT_STATUSES = ["Clôturé", "En cours", "Réouvert"]
INCIDENT_STATUS_WEIGHTS = [0.82, 0.12, 0.06]

MAINTENANCE_TYPES = [
    "Préventive",
    "Corrective",
    "Inspection",
    "Calibration",
    "Remplacement",
    "Diagnostic",
]

MAINTENANCE_RESULTS = [
    "Résolu",
    "Partiellement résolu",
    "À surveiller",
    "Intervention reprogrammée",
]

SUPERVISION_STATUSES = ["Normal", "Warning", "Alarm", "Maintenance", "Out of Service"]
SUPERVISION_STATUS_WEIGHTS = [0.72, 0.14, 0.07, 0.05, 0.02]


def random_datetime(start: datetime, end: datetime) -> datetime:
    """Retourne un datetime aléatoire entre deux bornes."""
    delta_seconds = int((end - start).total_seconds())
    offset = random.randint(0, max(delta_seconds, 1))
    return start + timedelta(seconds=offset)


def criticality_to_score(level: str) -> int:
    mapping = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
    return mapping[level]


# ---------------------------------------------------------------------------
# 1. Génération des équipements (assets.csv)
# ---------------------------------------------------------------------------

def generate_assets() -> pd.DataFrame:
    rows = []
    for i in range(1, N_ASSETS + 1):
        asset_id = f"AST-{i:04d}"
        asset_type = random.choice(ASSET_TYPES)
        station = random.choice(STATIONS)
        line = random.choice(STATION_TO_LINES[station])
        zone = random.choice(ZONES)
        criticality_level = random.choices(CRITICALITY_LEVELS, weights=CRITICALITY_WEIGHTS, k=1)[0]
        installation_year = random.randint(2005, 2023)
        manufacturer = random.choice(MANUFACTURERS)
        nominal_status = random.choices(NOMINAL_STATUSES, weights=NOMINAL_STATUS_WEIGHTS, k=1)[0]

        rows.append(
            {
                "asset_id": asset_id,
                "asset_type": asset_type,
                "station": station,
                "line": line,
                "zone": zone,
                "criticality_level": criticality_level,
                "installation_year": installation_year,
                "manufacturer": manufacturer,
                "nominal_status": nominal_status,
            }
        )

    df = pd.DataFrame(rows)

    # Introduction de quelques valeurs manquantes réalistes
    missing_idx = df.sample(frac=0.03, random_state=SEED).index
    df.loc[missing_idx, "manufacturer"] = np.nan

    missing_idx_2 = df.sample(frac=0.02, random_state=SEED + 1).index
    df.loc[missing_idx_2, "installation_year"] = np.nan

    return df


# ---------------------------------------------------------------------------
# 2. Génération des incidents (incidents.csv)
# ---------------------------------------------------------------------------

def generate_incidents(assets_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Poids d'échantillonnage des équipements : un équipement critique a plus
    # de chances d'être tiré, donc plus de chances d'accumuler des incidents.
    asset_weights = assets_df["criticality_level"].map(criticality_to_score).values
    asset_weights = asset_weights / asset_weights.sum()

    for i in range(1, N_INCIDENTS + 1):
        incident_id = f"INC-{i:05d}"
        asset_row = assets_df.sample(weights=asset_weights).iloc[0]
        asset_id = asset_row["asset_id"]
        crit_score = criticality_to_score(asset_row["criticality_level"])

        start_time = random_datetime(START_DATE, END_DATE)

        # Sévérité influencée par la criticité de l'équipement
        if crit_score == 4:
            severity_weights = [0.05, 0.20, 0.35, 0.40]
        elif crit_score == 3:
            severity_weights = [0.10, 0.30, 0.35, 0.25]
        elif crit_score == 2:
            severity_weights = [0.25, 0.40, 0.25, 0.10]
        else:
            severity_weights = [0.45, 0.35, 0.15, 0.05]

        severity = random.choices(SEVERITIES, weights=severity_weights, k=1)[0]

        # Durée de l'incident corrélée à la sévérité
        duration_map = {
            "Low": (5, 45),
            "Medium": (20, 120),
            "High": (60, 240),
            "Critical": (120, 480),
        }
        low, high = duration_map[severity]
        duration_minutes = random.randint(low, high)
        end_time = start_time + timedelta(minutes=duration_minutes)

        incident_type = random.choice(INCIDENT_TYPES)
        root_cause = random.choice(ROOT_CAUSES)

        # Retard et trains impactés corrélés à la sévérité
        delay_map = {
            "Low": (0, 10),
            "Medium": (5, 30),
            "High": (15, 60),
            "Critical": (30, 150),
        }
        d_low, d_high = delay_map[severity]
        delay_minutes = random.randint(d_low, d_high)

        affected_trains_map = {
            "Low": (0, 2),
            "Medium": (1, 4),
            "High": (2, 8),
            "Critical": (4, 15),
        }
        a_low, a_high = affected_trains_map[severity]
        affected_trains = random.randint(a_low, a_high)

        status = random.choices(INCIDENT_STATUSES, weights=INCIDENT_STATUS_WEIGHTS, k=1)[0]
        # Un incident "en cours" ne peut pas avoir de date de fin
        if status == "En cours":
            end_time = pd.NaT

        rows.append(
            {
                "incident_id": incident_id,
                "asset_id": asset_id,
                "start_time": start_time,
                "end_time": end_time,
                "incident_type": incident_type,
                "severity": severity,
                "root_cause": root_cause,
                "delay_minutes": delay_minutes,
                "affected_trains": affected_trains,
                "status": status,
            }
        )

    df = pd.DataFrame(rows)

    # Quelques valeurs manquantes réalistes sur root_cause et delay_minutes
    missing_idx = df.sample(frac=0.03, random_state=SEED + 2).index
    df.loc[missing_idx, "root_cause"] = np.nan

    missing_idx_2 = df.sample(frac=0.02, random_state=SEED + 3).index
    df.loc[missing_idx_2, "delay_minutes"] = np.nan

    return df


# ---------------------------------------------------------------------------
# 3. Génération de la maintenance (maintenance.csv)
# ---------------------------------------------------------------------------

def generate_maintenance(assets_df: pd.DataFrame, incidents_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    asset_weights = assets_df["criticality_level"].map(criticality_to_score).values
    asset_weights = asset_weights / asset_weights.sum()

    # Une partie des interventions est corrective, liée à un incident existant
    n_corrective_from_incidents = int(N_MAINTENANCE * 0.35)
    sampled_incidents = incidents_df.sample(
        n=min(n_corrective_from_incidents, len(incidents_df)), random_state=SEED
    )

    maintenance_counter = 1

    for _, incident in sampled_incidents.iterrows():
        maintenance_id = f"MNT-{maintenance_counter:05d}"
        maintenance_counter += 1

        asset_id = incident["asset_id"]
        # Intervention corrective peu après l'incident
        base_time = incident["start_time"]
        if pd.isna(base_time):
            base_time = random_datetime(START_DATE, END_DATE)
        intervention_date = base_time + timedelta(hours=random.randint(1, 72))
        if intervention_date > END_DATE:
            intervention_date = END_DATE - timedelta(days=random.randint(0, 5))

        maintenance_type = "Corrective"
        duration_minutes = random.randint(30, 300)
        action_performed = random.choice(
            [
                "Remplacement de composant",
                "Réinitialisation système",
                "Réparation câblage",
                "Nettoyage et recalibrage",
                "Mise à jour firmware",
                "Resserrage des connexions",
            ]
        )
        result = random.choices(
            MAINTENANCE_RESULTS, weights=[0.55, 0.20, 0.15, 0.10], k=1
        )[0]
        next_planned_check = intervention_date + timedelta(days=random.randint(30, 180))

        rows.append(
            {
                "maintenance_id": maintenance_id,
                "asset_id": asset_id,
                "intervention_date": intervention_date,
                "maintenance_type": maintenance_type,
                "duration_minutes": duration_minutes,
                "action_performed": action_performed,
                "result": result,
                "next_planned_check": next_planned_check,
            }
        )

    # Le reste des interventions est généré de façon plus générale
    n_remaining = N_MAINTENANCE - len(rows)
    for _ in range(n_remaining):
        maintenance_id = f"MNT-{maintenance_counter:05d}"
        maintenance_counter += 1

        asset_row = assets_df.sample(weights=asset_weights).iloc[0]
        asset_id = asset_row["asset_id"]

        intervention_date = random_datetime(START_DATE, END_DATE)
        maintenance_type = random.choices(
            MAINTENANCE_TYPES,
            weights=[0.40, 0.15, 0.20, 0.10, 0.08, 0.07],
            k=1,
        )[0]

        duration_map = {
            "Préventive": (20, 90),
            "Corrective": (30, 300),
            "Inspection": (15, 60),
            "Calibration": (20, 80),
            "Remplacement": (60, 240),
            "Diagnostic": (15, 90),
        }
        low, high = duration_map[maintenance_type]
        duration_minutes = random.randint(low, high)

        action_performed = random.choice(
            [
                "Remplacement de composant",
                "Réinitialisation système",
                "Réparation câblage",
                "Nettoyage et recalibrage",
                "Mise à jour firmware",
                "Resserrage des connexions",
                "Contrôle visuel et fonctionnel",
                "Test de communication",
            ]
        )
        result = random.choices(
            MAINTENANCE_RESULTS, weights=[0.60, 0.18, 0.14, 0.08], k=1
        )[0]
        next_planned_check = intervention_date + timedelta(days=random.randint(30, 180))

        rows.append(
            {
                "maintenance_id": maintenance_id,
                "asset_id": asset_id,
                "intervention_date": intervention_date,
                "maintenance_type": maintenance_type,
                "duration_minutes": duration_minutes,
                "action_performed": action_performed,
                "result": result,
                "next_planned_check": next_planned_check,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("intervention_date").reset_index(drop=True)

    # Valeurs manquantes réalistes
    missing_idx = df.sample(frac=0.02, random_state=SEED + 4).index
    df.loc[missing_idx, "next_planned_check"] = np.nan

    return df


# ---------------------------------------------------------------------------
# 4. Génération des logs de supervision (supervision_logs.csv)
# ---------------------------------------------------------------------------

def generate_supervision_logs(assets_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    asset_weights = assets_df["criticality_level"].map(criticality_to_score).values
    asset_weights = asset_weights / asset_weights.sum()

    for i in range(1, N_SUPERVISION_LOGS + 1):
        asset_row = assets_df.sample(weights=asset_weights).iloc[0]
        asset_id = asset_row["asset_id"]
        crit_score = criticality_to_score(asset_row["criticality_level"])

        timestamp = random_datetime(START_DATE, END_DATE)

        if crit_score >= 3:
            status_weights = [0.62, 0.20, 0.10, 0.06, 0.02]
        else:
            status_weights = SUPERVISION_STATUS_WEIGHTS

        status = random.choices(SUPERVISION_STATUSES, weights=status_weights, k=1)[0]

        if status == "Normal":
            temperature = round(random.gauss(35, 4), 1)
            voltage = round(random.gauss(220, 5), 1)
            signal_quality = round(random.uniform(85, 100), 1)
            response_time_ms = round(random.gauss(50, 10), 1)
            alarm_flag = 0
        elif status == "Warning":
            temperature = round(random.gauss(48, 5), 1)
            voltage = round(random.gauss(210, 8), 1)
            signal_quality = round(random.uniform(60, 85), 1)
            response_time_ms = round(random.gauss(120, 25), 1)
            alarm_flag = 0
        elif status == "Alarm":
            temperature = round(random.gauss(62, 6), 1)
            voltage = round(random.gauss(195, 12), 1)
            signal_quality = round(random.uniform(30, 60), 1)
            response_time_ms = round(random.gauss(250, 50), 1)
            alarm_flag = 1
        elif status == "Maintenance":
            temperature = round(random.gauss(30, 3), 1)
            voltage = round(random.gauss(0, 1), 1)
            signal_quality = round(random.uniform(0, 20), 1)
            response_time_ms = np.nan
            alarm_flag = 0
        else:  # Out of Service
            temperature = np.nan
            voltage = 0.0
            signal_quality = 0.0
            response_time_ms = np.nan
            alarm_flag = 1

        response_time_ms = max(response_time_ms, 1) if not pd.isna(response_time_ms) else response_time_ms

        rows.append(
            {
                "timestamp": timestamp,
                "asset_id": asset_id,
                "status": status,
                "temperature": temperature,
                "voltage": max(voltage, 0),
                "signal_quality": max(min(signal_quality, 100), 0),
                "response_time_ms": response_time_ms,
                "alarm_flag": alarm_flag,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Valeurs manquantes réalistes supplémentaires (capteur qui ne répond pas)
    missing_idx = df.sample(frac=0.025, random_state=SEED + 5).index
    df.loc[missing_idx, "signal_quality"] = np.nan

    return df


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Génération des équipements...")
    assets_df = generate_assets()

    print("Génération des incidents...")
    incidents_df = generate_incidents(assets_df)

    print("Génération des interventions de maintenance...")
    maintenance_df = generate_maintenance(assets_df, incidents_df)

    print("Génération des logs de supervision...")
    supervision_df = generate_supervision_logs(assets_df)

    assets_df.to_csv(f"{OUTPUT_DIR}/assets.csv", index=False)
    incidents_df.to_csv(f"{OUTPUT_DIR}/incidents.csv", index=False)
    maintenance_df.to_csv(f"{OUTPUT_DIR}/maintenance.csv", index=False)
    supervision_df.to_csv(f"{OUTPUT_DIR}/supervision_logs.csv", index=False)

    print("\nFichiers générés dans data/raw/ :")
    print(f"  - assets.csv            ({len(assets_df)} lignes)")
    print(f"  - incidents.csv         ({len(incidents_df)} lignes)")
    print(f"  - maintenance.csv       ({len(maintenance_df)} lignes)")
    print(f"  - supervision_logs.csv  ({len(supervision_df)} lignes)")


if __name__ == "__main__":
    main()
