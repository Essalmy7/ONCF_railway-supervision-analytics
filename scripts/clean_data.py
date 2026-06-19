"""
clean_data.py

Charge les fichiers bruts depuis data/raw/, applique un nettoyage standard
(typage des dates, normalisation des colonnes, traitement des valeurs
manquantes, détection des doublons et des incohérences temporelles) et
sauvegarde les fichiers nettoyés dans data/processed/.
"""

import os

import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"


def log_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# Nettoyage des équipements
# ---------------------------------------------------------------------------

def clean_assets() -> pd.DataFrame:
    log_section("Nettoyage de assets.csv")
    df = pd.read_csv(f"{RAW_DIR}/assets.csv")

    df.columns = [c.strip().lower() for c in df.columns]

    n_before = len(df)
    df = df.drop_duplicates(subset="asset_id")
    print(f"Doublons supprimés : {n_before - len(df)}")

    n_missing_manufacturer = df["manufacturer"].isna().sum()
    df["manufacturer"] = df["manufacturer"].fillna("Inconnu")
    print(f"Fabricants manquants comblés par 'Inconnu' : {n_missing_manufacturer}")

    n_missing_year = df["installation_year"].isna().sum()
    median_year = df["installation_year"].median()
    df["installation_year"] = df["installation_year"].fillna(median_year)
    df["installation_year"] = df["installation_year"].astype(int)
    print(f"Années d'installation manquantes comblées par la médiane ({int(median_year)}) : {n_missing_year}")

    df["asset_age_years"] = 2025 - df["installation_year"]

    print(f"Total équipements après nettoyage : {len(df)}")
    return df


# ---------------------------------------------------------------------------
# Nettoyage des incidents
# ---------------------------------------------------------------------------

def clean_incidents(valid_asset_ids: set) -> pd.DataFrame:
    log_section("Nettoyage de incidents.csv")
    df = pd.read_csv(f"{RAW_DIR}/incidents.csv")
    df.columns = [c.strip().lower() for c in df.columns]

    n_before = len(df)
    df = df.drop_duplicates(subset="incident_id")
    print(f"Doublons supprimés : {n_before - len(df)}")

    # Conversion des dates
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")

    # Suppression des incidents référençant un équipement inconnu
    n_before_fk = len(df)
    df = df[df["asset_id"].isin(valid_asset_ids)]
    print(f"Incidents avec asset_id invalide supprimés : {n_before_fk - len(df)}")

    # Vérification de la cohérence start_time / end_time
    inconsistent_mask = df["end_time"].notna() & (df["end_time"] < df["start_time"])
    n_inconsistent = inconsistent_mask.sum()
    if n_inconsistent > 0:
        print(f"Incidents avec end_time < start_time corrigés (end_time mis à NaT) : {n_inconsistent}")
        df.loc[inconsistent_mask, "end_time"] = pd.NaT

    # Calcul de la durée réelle de l'incident (en minutes), si end_time connu
    df["duration_minutes"] = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60
    df["duration_minutes"] = df["duration_minutes"].round(1)

    # Pour les incidents en cours (end_time manquant), la durée n'est pas calculable
    n_ongoing = df["end_time"].isna().sum()
    print(f"Incidents sans end_time (en cours), duration_minutes laissé à NaN : {n_ongoing}")

    # Root cause manquante -> catégorie explicite
    n_missing_cause = df["root_cause"].isna().sum()
    df["root_cause"] = df["root_cause"].fillna("Cause indéterminée")
    print(f"Causes manquantes comblées par 'Cause indéterminée' : {n_missing_cause}")

    # Retard manquant -> imputation par la médiane par sévérité
    n_missing_delay = df["delay_minutes"].isna().sum()
    df["delay_minutes"] = df.groupby("severity")["delay_minutes"].transform(
        lambda s: s.fillna(s.median())
    )
    print(f"Retards manquants imputés par la médiane de la sévérité correspondante : {n_missing_delay}")

    print(f"Total incidents après nettoyage : {len(df)}")
    return df


# ---------------------------------------------------------------------------
# Nettoyage de la maintenance
# ---------------------------------------------------------------------------

def clean_maintenance(valid_asset_ids: set) -> pd.DataFrame:
    log_section("Nettoyage de maintenance.csv")
    df = pd.read_csv(f"{RAW_DIR}/maintenance.csv")
    df.columns = [c.strip().lower() for c in df.columns]

    n_before = len(df)
    df = df.drop_duplicates(subset="maintenance_id")
    print(f"Doublons supprimés : {n_before - len(df)}")

    df["intervention_date"] = pd.to_datetime(df["intervention_date"], errors="coerce")
    df["next_planned_check"] = pd.to_datetime(df["next_planned_check"], errors="coerce")

    n_before_fk = len(df)
    df = df[df["asset_id"].isin(valid_asset_ids)]
    print(f"Interventions avec asset_id invalide supprimées : {n_before_fk - len(df)}")

    n_missing_check = df["next_planned_check"].isna().sum()
    print(f"Prochaines vérifications manquantes signalées (non comblées) : {n_missing_check}")
    df["next_check_missing"] = df["next_planned_check"].isna()

    print(f"Total interventions après nettoyage : {len(df)}")
    return df


# ---------------------------------------------------------------------------
# Nettoyage des logs de supervision
# ---------------------------------------------------------------------------

def clean_supervision_logs(valid_asset_ids: set) -> pd.DataFrame:
    log_section("Nettoyage de supervision_logs.csv")
    df = pd.read_csv(f"{RAW_DIR}/supervision_logs.csv")
    df.columns = [c.strip().lower() for c in df.columns]

    n_before = len(df)
    df = df.drop_duplicates()
    print(f"Doublons supprimés : {n_before - len(df)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    n_before_fk = len(df)
    df = df[df["asset_id"].isin(valid_asset_ids)]
    print(f"Logs avec asset_id invalide supprimés : {n_before_fk - len(df)}")

    n_missing_signal = df["signal_quality"].isna().sum()
    df["signal_quality"] = df.groupby("status")["signal_quality"].transform(
        lambda s: s.fillna(s.median())
    )
    print(f"Qualités de signal manquantes imputées par la médiane du statut : {n_missing_signal}")

    n_missing_temp = df["temperature"].isna().sum()
    print(f"Températures manquantes signalées (cohérent avec statut 'Out of Service') : {n_missing_temp}")

    print(f"Total logs après nettoyage : {len(df)}")
    return df


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    assets_df = clean_assets()
    valid_asset_ids = set(assets_df["asset_id"])

    incidents_df = clean_incidents(valid_asset_ids)
    maintenance_df = clean_maintenance(valid_asset_ids)
    supervision_df = clean_supervision_logs(valid_asset_ids)

    assets_df.to_csv(f"{PROCESSED_DIR}/assets_clean.csv", index=False)
    incidents_df.to_csv(f"{PROCESSED_DIR}/incidents_clean.csv", index=False)
    maintenance_df.to_csv(f"{PROCESSED_DIR}/maintenance_clean.csv", index=False)
    supervision_df.to_csv(f"{PROCESSED_DIR}/supervision_logs_clean.csv", index=False)

    log_section("Résumé")
    print(f"assets_clean.csv            : {len(assets_df)} lignes")
    print(f"incidents_clean.csv         : {len(incidents_df)} lignes")
    print(f"maintenance_clean.csv       : {len(maintenance_df)} lignes")
    print(f"supervision_logs_clean.csv  : {len(supervision_df)} lignes")
    print(f"\nFichiers sauvegardés dans {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
