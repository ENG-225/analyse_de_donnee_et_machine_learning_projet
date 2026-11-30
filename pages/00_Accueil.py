"""Accueil de StatLab : importation des données, contrôles de qualité et parcours recommandé."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.loader import list_excel_sheets
from utils.cache import cached_load_dataset
from utils.errors import report
from utils.limits import check_dataframe
from utils.state import get_working_df, has_dataset, init_state, set_dataset
from utils.ui import feature_cards, hero, kpi_cards, section_card, sidebar_info
from utils.validation import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS, validate_file

init_state()

hero(
    "StatLab",
    "Analyse statistique et modélisation, de l'exploration au Machine Learning et au Deep Learning, sans écrire de code.",
    badges=["Statistiques", "Analyses factorielles", "Régressions", "Machine Learning", "Deep Learning", "Assistant IA", "Rapports"],
)

section_card("Importer votre jeu de données",
             f"Formats acceptés : {', '.join(sorted(SUPPORTED_EXTENSIONS))}. Taille maximale : {MAX_FILE_SIZE_MB} Mo.")

uploaded = st.file_uploader(
    "Fichier de données",
    type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
    label_visibility="collapsed",
)

sheet_name = None
raw = None
if uploaded is not None:
    raw = uploaded.getvalue()
    try:
        validate_file(uploaded.name, len(raw))
        if Path(uploaded.name).suffix.lower() in {".xlsx", ".xls"}:
            sheets = list_excel_sheets(raw, uploaded.name)
            if len(sheets) > 1:
                sheet_name = st.selectbox("Feuille à importer", sheets)
            elif sheets:
                sheet_name = sheets[0]
    except Exception as exc:
        report(exc, "contrôle du fichier")
        uploaded = None

if uploaded is not None and st.button("Charger les données", type="primary", use_container_width=True):
    with st.spinner("Lecture et contrôle du fichier…"):
        try:
            df = cached_load_dataset(raw, uploaded.name, sheet_name)
            warnings = check_dataframe(df)
        except Exception as exc:
            report(exc, "chargement")
        else:
            set_dataset(df, uploaded.name)
            st.toast(f"« {uploaded.name} » chargé avec succès.", icon="✅")
            for message in warnings:
                st.warning(message)

if has_dataset():
    df = get_working_df()
    st.markdown("### Vue d'ensemble")
    missing_pct = float(df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100) if df.size else 0.0
    kpi_cards([
        ("📋", "Observations", f"{df.shape[0]:,}".replace(",", " ")),
        ("🧾", "Variables", str(df.shape[1])),
        ("🕳️", "Valeurs manquantes", f"{missing_pct:.1f} %"),
        ("🗂️", "Doublons", f"{int(df.duplicated().sum()):,}".replace(",", " ")),
    ])
    st.markdown("### Aperçu")
    st.dataframe(df.head(10), hide_index=True, use_container_width=True)

st.markdown("### Parcours recommandé")
feature_cards([
    ("1", "Explorer", "Tableau de bord et qualité des données pour comprendre votre jeu."),
    ("2", "Nettoyer", "Doublons, imputations, encodage et transformations, annulables à tout moment."),
    ("3", "Analyser", "Univariée, bivariée, ACP, AFC et ACM pour décrire les relations."),
    ("4", "Modéliser", "Régressions, Machine Learning, Deep Learning et comparaison sur un protocole unique."),
    ("5", "Interpréter", "Assistant IA et explications, avec les calculs de l'application comme source."),
    ("6", "Exporter", "Données, tableaux, graphiques et rapport HTML ou PDF."),
])

sidebar_info()