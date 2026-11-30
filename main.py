"""Point d'entrée de StatLab : navigation, thème et journalisation.

Lancement : .venv\\Scripts\\python.exe -m streamlit run main.py
"""
from __future__ import annotations

import streamlit as st

from utils.logging_config import setup_logging
from utils.ui import load_css

setup_logging()
st.set_page_config(
    page_title="StatLab : analyse statistique et modélisation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css()

PAGES = {
    "Démarrer": [
        st.Page("pages/00_Accueil.py", title="Accueil", icon="🏠", default=True),
    ],
    "Données": [
        st.Page("pages/1_Tableau_de_bord.py", title="Tableau de bord", icon="📈"),
        st.Page("pages/2_Qualite_des_donnees.py", title="Qualité des données", icon="🔎"),
        st.Page("pages/3_Nettoyage.py", title="Nettoyage et préparation", icon="🧹"),
    ],
    "Statistiques": [
        st.Page("pages/4_Analyse_univariee.py", title="Analyse univariée", icon="📊"),
        st.Page("pages/8_Analyse_bivariee.py", title="Analyse bivariée", icon="⚖️"),
        st.Page("pages/5_ACP.py", title="ACP", icon="🧭"),
        st.Page("pages/6_AFC.py", title="AFC", icon="🔗"),
        st.Page("pages/7_ACM.py", title="ACM", icon="🧩"),
    ],
    "Modèles": [
        st.Page("pages/9_Regression_lineaire.py", title="Régression linéaire", icon="📐"),
        st.Page("pages/10_Regression_logistique.py", title="Régression logistique", icon="🎯"),
        st.Page("pages/11_Machine_Learning.py", title="Machine Learning", icon="🤖"),
        st.Page("pages/12_Deep_Learning.py", title="Deep Learning", icon="🧠"),
        st.Page("pages/13_Comparaison_globale.py", title="Comparaison globale", icon="🏆"),
    ],
    "Assistant et rapport": [
        st.Page("pages/14_Assistant_IA.py", title="Assistant IA", icon="💬"),
        st.Page("pages/15_Rapport_et_export.py", title="Rapport et exports", icon="📄"),
    ],
}

navigation = st.navigation(PAGES, position="sidebar")
navigation.run()