"""Point d'entrée : importation des données, contrôles de qualité et présentation de l'application.

Lancement : .venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.loader import list_excel_sheets
from utils.cache import cached_load_dataset
from utils.errors import report
from utils.limits import check_dataframe
from utils.logging_config import setup_logging
from utils.state import get_working_df, has_dataset, init_state, set_dataset
from utils.ui import load_css, sidebar_info
from utils.validation import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS, validate_file

setup_logging()
st.set_page_config(page_title="Analyse statistique exploratoire", page_icon="📊", layout="wide")
init_state()
load_css()

st.title("📊 Analyse statistique exploratoire")
st.markdown("Importez votre jeu de données pour l'explorer, le nettoyer et l'analyser, sans écrire de code.")

uploaded = st.file_uploader(
    "Fichier de données",
    type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
    help=f"Formats : {', '.join(sorted(SUPPORTED_EXTENSIONS))}. Taille maximale : {MAX_FILE_SIZE_MB} Mo.",
)

if uploaded is not None:
    raw = uploaded.getvalue()
    sheet_name = None
    try:
        validate_file(uploaded.name, len(raw))
        suffix = Path(uploaded.name).suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            sheets = list_excel_sheets(raw, uploaded.name)
            if len(sheets) > 1:
                sheet_name = st.selectbox("Feuille à importer", sheets)
            elif sheets:
                sheet_name = sheets[0]
    except Exception as exc:
        report(exc, "contrôle du fichier")
        uploaded = None

if uploaded is not None and st.button("Charger les données", type="primary"):
    with st.spinner("Lecture et contrôle du fichier…"):
        try:
            df = cached_load_dataset(raw, uploaded.name, sheet_name)
            warnings = check_dataframe(df)
        except Exception as exc:
            report(exc, "chargement")
        else:
            set_dataset(df, uploaded.name)
            st.success(f"Fichier « {uploaded.name} » chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
            for message in warnings:
                st.warning(message)

if has_dataset():
    df = get_working_df()
    st.subheader("Aperçu des premières lignes")
    st.dataframe(df.head(10), hide_index=True)
    st.info("Consultez le menu latéral pour accéder aux analyses, aux modèles, à l'assistant et au rapport.")

sidebar_info()