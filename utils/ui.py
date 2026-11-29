"""Éléments d'interface réutilisables entre les pages."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils.state import get_active_name, get_working_df, has_dataset

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def load_css() -> None:
    """Injecte la feuille de styles personnalisée."""
    css_file = ASSETS_DIR / "style.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def sidebar_info() -> None:
    """Affiche le fichier actif et ses dimensions dans la barre latérale."""
    with st.sidebar:
        st.markdown("### Jeu de données actif")
        if has_dataset():
            df = get_working_df()
            st.write(f"**Fichier :** {get_active_name()}")
            st.write(f"**Dimensions :** {df.shape[0]:,} lignes × {df.shape[1]} colonnes".replace(",", " "))
        else:
            st.info("Aucune donnée chargée.")


def require_dataset() -> None:
    """Interrompt la page si aucune donnée n'est chargée."""
    if not has_dataset():
        st.warning("Aucune donnée n'est chargée. Importez un fichier depuis la page d'accueil.")
        st.page_link("app.py", label="Aller à l'importation", icon="📂")
        st.stop()