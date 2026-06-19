# Analyse de supervision ferroviaire et maintenance des équipements critiques

## Présentation générale

Ce projet propose une chaîne d’analyse de données pour la supervision ferroviaire et le suivi de maintenance des équipements critiques.

Il a été réalisé dans le prolongement d’un stage d’observation à l’ONCF, autour des problématiques de supervision, de disponibilité, de continuité de service et de maintenance des installations techniques ferroviaires.

L’objectif est de transformer des données de supervision, d’incidents et de maintenance en indicateurs exploitables pour l’analyse de la fiabilité des équipements, l’identification des actifs critiques et l’aide à la décision opérationnelle.


## Contexte et motivation

Un système ferroviaire repose sur plusieurs équipements critiques : signalisation, aiguillages, circuits de voie, postes électriques, systèmes de communication et capteurs de présence.

La disponibilité de ces équipements est essentielle pour garantir :

- la sécurité de l’exploitation ;
- la continuité du service ;
- la fiabilité des circulations ;
- la réduction des incidents techniques ;
- la maîtrise des retards ;
- l’optimisation des interventions de maintenance.

Dans ce contexte, l’analyse des données de supervision permet de mieux comprendre les incidents, de suivre les tendances, de prioriser les équipements à surveiller et d’appuyer les décisions de maintenance.

---

## Problématique

La problématique traitée dans ce projet est la suivante :

```text
Comment exploiter des données de supervision et de maintenance ferroviaire pour identifier les équipements critiques, suivre leur disponibilité, prioriser les interventions et améliorer la continuité de service ?
```

---

## Objectifs du projet

Le projet vise à :

- nettoyer et standardiser les données d’équipements, d’incidents, de maintenance et de supervision ;
- calculer des indicateurs de fiabilité, disponibilité, maintenance et impact opérationnel ;
- identifier les équipements les plus critiques selon les incidents, l’indisponibilité et les retards générés ;
- produire des visualisations pour faciliter l’analyse ;
- développer un dashboard interactif de supervision ;
- ajouter un module simple de prédiction du risque d’incident grave par équipement.

---

## Données utilisées

Le projet repose sur quatre fichiers principaux.

### assets.csv

Ce fichier décrit les équipements ferroviaires suivis.

Colonnes principales :

```text
asset_id
asset_type
station
line
zone
criticality_level
installation_year
manufacturer
nominal_status
```

Types d’équipements représentés :

```text
Signalisation
Aiguillage
Circuit de voie
Poste électrique
Système de communication
Capteur de présence
```

---

### incidents.csv

Ce fichier contient l’historique des incidents techniques.

Colonnes principales :

```text
incident_id
asset_id
start_time
end_time
incident_type
severity
root_cause
delay_minutes
affected_trains
status
```

Exemples de types d’incidents :

```text
Perte de communication
Défaut alimentation
Signal instable
Blocage aiguillage
Défaut capteur
Surchauffe
Dégradation de signal
```

---

### maintenance.csv

Ce fichier contient les interventions de maintenance.

Colonnes principales :

```text
maintenance_id
asset_id
intervention_date
maintenance_type
duration_minutes
action_performed
result
next_planned_check
```

Types de maintenance :

```text
Préventive
Corrective
Inspection
Calibration
Remplacement
Diagnostic
```

---

### supervision_logs.csv

Ce fichier contient des logs de supervision simples.

Colonnes principales :

```text
timestamp
asset_id
status
temperature
voltage
signal_quality
response_time_ms
alarm_flag
```

Les statuts possibles sont :

```text
Normal
Warning
Alarm
Maintenance
Out of Service
```

---

## Architecture du projet

Le projet suit une architecture simple et structurée.


Nettoyage et standardisation des données
        |
        v
Calcul des KPI
        |
        v
Score de criticité des équipements
        |
        v
Module de prédiction du risque d’incident
        |
        v
Visualisations
        |
        v
Dashboard Streamlit
```

Cette architecture permet de passer de données brutes à des indicateurs exploitables pour la supervision et l’aide à la décision.

---

## Fonctionnement du pipeline


### 1. Nettoyage des données

Le script suivant nettoie et standardise les données :

```bash
python scripts/clean_data.py
```

Les traitements réalisés incluent :

- standardisation des colonnes textuelles ;
- conversion des dates ;
- calcul de la durée des incidents ;
- gestion des valeurs manquantes ;
- contrôle des doublons ;
- vérification de la cohérence entre dates de début et dates de fin ;
- création de variables utiles comme l’âge des équipements.

Les fichiers propres sont sauvegardés dans `data/processed/`.

---

### 2. Calcul des KPI

Le script suivant calcule les indicateurs de performance :

```bash
python scripts/compute_kpis.py
```

Les KPI calculés sont organisés en quatre familles.

KPI globaux :

- nombre total d’équipements ;
- nombre total d’incidents ;
- nombre total d’interventions de maintenance ;
- taux d’incidents critiques ;
- retard total généré ;
- nombre total de trains impactés.

KPI de fiabilité :

- nombre d’incidents par équipement ;
- nombre d’incidents par type d’équipement ;
- durée moyenne d’incident ;
- MTTR estimé ;
- disponibilité estimée par équipement.

KPI de maintenance :

- nombre d’interventions préventives ;
- nombre d’interventions correctives ;
- ratio préventif / correctif ;
- durée moyenne des interventions ;
- taux de résolution.

KPI opérationnels :

- retard moyen par incident ;
- trains impactés par type d’équipement ;
- retard total par ligne ;
- zones les plus critiques ;
- équipements les plus impactants.

---

## Score de criticité

Un score de criticité est calculé pour chaque équipement afin de prioriser les actifs à surveiller.

La formule utilisée est :

```text
score_criticité =
0.35 × incidents_normalisés
+ 0.30 × durée_indisponibilité_normalisée
+ 0.20 × retard_total_normalisé
+ 0.15 × niveau_criticité_normalisé
```

Le score est ensuite ramené sur une échelle de 0 à 100.

Le fichier généré est :

```text
data/processed/asset_criticality_scores.csv
```

Il contient notamment :

```text
asset_id
asset_type
station
line
criticality_level
incidents_count
total_downtime_minutes
total_delay_minutes
estimated_availability
criticality_score
priority_level
```

Les niveaux de priorité sont :

```text
Low
Medium
High
Critical
```

---

## Module de prévention des incidents

Le projet contient également un module simple de machine learning pour estimer le risque d’incident grave par équipement.

Le script utilisé est :

```bash
python scripts/predict_incident_risk.py
```

Le modèle utilisé est une régression logistique, choisie pour sa simplicité et son interprétabilité.

L’objectif est d’estimer la probabilité qu’un équipement connaisse un incident de sévérité élevée, à partir de variables telles que :

- nombre d’incidents passés ;
- nombre d’interventions correctives ;
- taux d’alarmes ;
- température moyenne ;
- qualité moyenne du signal ;
- temps de réponse moyen ;
- âge de l’équipement ;
- niveau de criticité ;
- type d’équipement.

Le fichier généré est :

```text
data/processed/asset_risk_predictions.csv
```

Il contient pour chaque équipement :

```text
predicted_risk_probability
predicted_risk_category
```

Ce module n’a pas vocation à remplacer une expertise métier. Il sert d’outil indicatif pour prioriser la surveillance des équipements.

---

## Visualisations

Le script suivant génère plusieurs figures :

```bash
python scripts/generate_figures.py
```

Les figures sont sauvegardées dans :

```text
outputs/figures/
```

Visualisations produites :

- incidents par type d’équipement ;
- incidents par mois ;
- top 10 des équipements critiques ;
- disponibilité moyenne par type d’équipement ;
- répartition des maintenances ;
- retard total par ligne ;
- distribution du score de criticité.

Exemples de figures générées :

```text
outputs/figures/01_incidents_par_type_equipement.png
outputs/figures/02_incidents_par_mois.png
outputs/figures/03_top10_equipements_critiques.png
outputs/figures/04_disponibilite_par_type_equipement.png
outputs/figures/05_repartition_maintenance.png
outputs/figures/06_retard_total_par_ligne.png
outputs/figures/07_score_criticite_par_equipement.png
```

---

## Dashboard Streamlit

Le projet contient un dashboard interactif développé avec Streamlit.

Lancement :

```bash
streamlit run dashboard/app.py
```

Le dashboard permet de visualiser :

- le nombre d’incidents ;
- le retard total généré ;
- la disponibilité moyenne ;
- le nombre d’équipements critiques ;
- les incidents par type d’équipement ;
- l’évolution mensuelle des incidents ;
- les équipements les plus critiques ;
- la répartition des maintenances ;
- le retard total par ligne ;
- les probabilités de risque prédites par équipement.

Des filtres permettent d’analyser les résultats par :

- ligne ;
- station ;
- type d’équipement.

---

## Résultats obtenus sur le jeu de données fourni

Sur le jeu de données , le pipeline produit les résultats globaux suivants :

```text
Nombre d’équipements : 120
Nombre d’incidents : 300
Nombre d’interventions de maintenance : 220
Taux d’incidents critiques : 20.33 %
Retard total généré : 10 611 minutes
Nombre total de trains impactés : 1 302
Durée moyenne d’incident : 135.9 minutes
MTTR estimé : 135.9 minutes
Disponibilité moyenne estimée : 99.93 %
Taux de résolution des interventions : 54.09 %
Retard moyen par incident : 35.4 minutes
```

Ces résultats servent à illustrer le fonctionnement de la chaîne d’analyse et ne doivent pas être interprétés comme des mesures réelles d’exploitation.

---

## Structure du dépôt

```text
.
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── assets.csv
│   │   ├── incidents.csv
│   │   ├── maintenance.csv
│   │   └── supervision_logs.csv
│   │
│   └── processed/
│       ├── assets_clean.csv
│       ├── incidents_clean.csv
│       ├── maintenance_clean.csv
│       ├── supervision_logs_clean.csv
│       ├── asset_criticality_scores.csv
│       └── asset_risk_predictions.csv
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── outputs/
│   ├── figures/
│   │   ├── 01_incidents_par_type_equipement.png
│   │   ├── 02_incidents_par_mois.png
│   │   ├── 03_top10_equipements_critiques.png
│   │   ├── 04_disponibilite_par_type_equipement.png
│   │   ├── 05_repartition_maintenance.png
│   │   ├── 06_retard_total_par_ligne.png
│   │   └── 07_score_criticite_par_equipement.png
│   │
│   └── reports/
│       ├── kpi_summary.csv
│       ├── incidents_per_asset.csv
│       ├── delay_by_line.csv
│       ├── top_zones_critical.csv
│       ├── trains_impacted_by_type.csv
│       └── risk_model_feature_importance.csv
│
├── scripts/
│   
│   ├── clean_data.py
│   ├── compute_kpis.py
│   ├── generate_figures.py
│   └── predict_incident_risk.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Essalmy7/railway-supervision-analytics.git
cd railway-supervision-analytics
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv
```

Sous Windows :

```bash
venv\Scripts\activate
```

Sous Linux ou macOS :

```bash
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## Exécution du projet

Exécuter les scripts dans l’ordre suivant :

```bash
python scripts/clean_data.py
```

```bash
python scripts/compute_kpis.py
```

```bash
python scripts/predict_incident_risk.py
```

```bash
python scripts/generate_figures.py
```

Lancer ensuite le dashboard :

```bash
streamlit run dashboard/app.py
```

---

## Notebook d’analyse exploratoire

Le notebook suivant permet d’explorer les données et les résultats :

```text
notebooks/exploratory_analysis.ipynb
```

Il couvre notamment :

- l’aperçu des tables ;
- la qualité des données ;
- l’analyse des incidents ;
- l’analyse de la maintenance ;
- l’analyse des retards ;
- l’analyse des équipements critiques ;
- la synthèse des principaux enseignements.

---

## Compétences mobilisées

Ce projet met en évidence plusieurs compétences :

- analyse de données avec Python ;
- nettoyage et préparation de données ;
- manipulation de données tabulaires avec Pandas ;
- calcul de KPI industriels ;
- analyse de fiabilité et disponibilité ;
- estimation du MTTR ;
- scoring de criticité ;
- visualisation de données ;
- dashboarding avec Streamlit ;
- modélisation prédictive simple avec scikit-learn ;
- interprétation des résultats pour l’aide à la décision ;
- compréhension des enjeux de supervision industrielle.

---

## Limites du projet

Le projet présente certaines limites :

- le MTTR est approché par la durée moyenne des incidents ;
- le module de prédiction reste volontairement simple ;
- le modèle ne prend pas en compte des contraintes opérationnelles réelles plus complexes ;
- le dashboard est local et n’est pas déployé en production.

---

## Améliorations possibles

Les améliorations futures peuvent inclure :

- ajouter des données de capteurs plus détaillées ;
- enrichir le modèle de risque avec des variables temporelles ;
- comparer plusieurs modèles de machine learning ;
- ajouter une détection d’anomalies sur les logs de supervision ;
- intégrer une base de données PostgreSQL ;
- créer un tableau de bord plus avancé ;
- ajouter des tests automatiques de qualité des données ;
- automatiser l’exécution complète du pipeline ;
- intégrer une analyse de tendance pour la maintenance préventive.

---



## Auteur

Zakaria Es-Salmy

Projet réalisé dans le prolongement d’un stage d’observation à l’ONCF
Casablanca, Maroc
