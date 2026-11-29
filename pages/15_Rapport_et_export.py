"""Rapport et exports : données nettoyées, tableaux, graphiques, rapport HTML et PDF."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from modules.reporting import exporters as ex
from modules.reporting import html_report, pdf_report
from modules.reporting.report_data import SECTION_KEYS, build_figures, build_report
from utils.cache import cached_profile
from utils.state import get_active_name, get_history, get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
FILES_KEY = "report_files"
SECTION_LABELS = {
    "description": "Description du jeu de données",
    "missing": "Bilan des valeurs manquantes",
    "transformations": "Transformations effectuées",
    "descriptive": "Statistiques descriptives",
    "tests": "Tests statistiques et interprétations",
    "models": "Résultats des modèles",
    "synthesis": "Synthèse",
}

load_css()
sidebar_info()
require_dataset()

st.title("📄 Rapport et exports")
st.caption("Tous les contenus sont calculés à partir des données et des résultats de la session en cours.")

df = get_working_df()
name = get_active_name() or "jeu_de_donnees"
stem = Path(name).stem or "donnees"
types, _ = cached_profile(df)
history = get_history()
extras = {
    "gcmp_output": st.session_state.get("gcmp_output"),
    "ml_output": st.session_state.get("ml_output"),
    "dl_output": st.session_state.get("dl_output"),
}

# 1. Données
st.subheader("1. Exporter les données nettoyées")
sep = st.radio("Séparateur CSV", [",", ";"], horizontal=True, key="exp_sep",
               help="Le point-virgule s'ouvre directement dans Excel en France.")
if len(df) > 1_000_000:
    st.warning("Le jeu de données dépasse la limite des feuilles Excel (1 048 576 lignes) : utilisez le CSV.")
c1, c2 = st.columns(2)
c1.download_button(
    "Télécharger les données nettoyées (CSV)",
    data=ex.dataframe_to_csv(df, sep),
    file_name=f"{stem}_nettoye.csv",
    mime="text/csv",
    key="dl_clean_csv",
)
c2.download_button(
    "Télécharger les données nettoyées (Excel)",
    data=ex.tables_to_excel({"Données nettoyées": df}),
    file_name=f"{stem}_nettoye.xlsx",
    mime=XLSX_MIME,
    key="dl_clean_xlsx",
)

# 2. Tableaux statistiques
st.subheader("2. Exporter les tableaux statistiques")
table_sections = st.multiselect(
    "Sections dont exporter les tableaux",
    ["description", "missing", "descriptive", "tests"],
    default=["descriptive", "tests"],
    format_func=lambda k: SECTION_LABELS[k],
    key="exp_table_sections",
)
if table_sections:
    tables_report = build_report(
        df, types, title="Tableaux", name=name, history=history, extras=extras,
        include=table_sections,
    )
    sheets = {}
    for section in tables_report.sections:
        for table in section.tables:
            sheets[f"{section.title} - {table.caption}"] = table.frame
    if sheets:
        choice = st.selectbox("Tableau à télécharger en CSV", list(sheets), key="exp_table_choice")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Télécharger ce tableau (CSV)",
            data=ex.dataframe_to_csv(sheets[choice], sep),
            file_name=f"{stem}_tableau.csv",
            mime="text/csv",
            key="dl_table_csv",
        )
        c2.download_button(
            "Télécharger tous les tableaux (Excel)",
            data=ex.tables_to_excel(sheets),
            file_name=f"{stem}_tableaux.xlsx",
            mime=XLSX_MIME,
            key="dl_tables_xlsx",
        )
    else:
        st.info("Aucun tableau à exporter pour ces sections.")

# 3. Graphiques
st.subheader("3. Graphiques")
numeric_cols = [c for c in df.columns if types[c] == NUMERIC]
cat_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]
chosen_num = st.multiselect("Variables numériques à représenter", numeric_cols, key="exp_fig_num")
chosen_cat = st.multiselect("Variables catégorielles à représenter", cat_cols, key="exp_fig_cat")
figures = build_figures(df, types, chosen_num, chosen_cat)
for index, (title, fig) in enumerate(figures):
    st.plotly_chart(fig, key=f"exp_fig_{index}")
    c1, c2 = st.columns(2)
    c1.download_button(
        "Graphique interactif (HTML)",
        data=ex.figure_to_html(fig, include_js=True),
        file_name=f"{stem}_graphique_{index + 1}.html",
        mime="text/html",
        key=f"dl_fig_html_{index}",
    )
    png = ex.figure_to_png(fig)
    if png is not None:
        c2.download_button(
            "Graphique (PNG)",
            data=png,
            file_name=f"{stem}_graphique_{index + 1}.png",
            mime="image/png",
            key=f"dl_fig_png_{index}",
        )
    else:
        c2.caption("PNG indisponible : installez kaleido pour activer l'export d'images.")

# 4. Rapport complet
st.subheader("4. Rapport complet (HTML ou PDF)")
title = st.text_input("Titre du rapport", value="Rapport d'analyse statistique", key="rep_title")
selected = st.multiselect(
    "Sections à inclure",
    list(SECTION_KEYS),
    default=list(SECTION_KEYS),
    format_func=lambda k: SECTION_LABELS[k],
    key="rep_sections",
)
include_figures = st.checkbox("Inclure les graphiques sélectionnés ci-dessus", value=bool(figures), key="rep_figs")

if st.button("Générer le rapport", type="primary", key="rep_generate"):
    if not selected:
        st.error("Sélectionnez au moins une section.")
    else:
        report = build_report(
            df, types, title=title, name=name, history=history, extras=extras,
            include=selected, selected_numeric=chosen_num or None,
            selected_categorical=chosen_cat or None,
        )
        fig_items, png_pairs = [], []
        if include_figures:
            for index, (fig_title, fig) in enumerate(figures):
                png = ex.figure_to_png(fig)
                fig_items.append({
                    "title": fig_title,
                    "html": ex.figure_to_html(fig, include_js=(index == 0)),
                    "png": png,
                })
                if png is not None:
                    png_pairs.append((fig_title, png))
        html_bytes = html_report.render_html(report, fig_items).encode("utf-8")
        pdf_bytes = pdf_report.build_pdf(report, png_pairs, figures_requested=include_figures)
        st.session_state[FILES_KEY] = {"html": html_bytes, "pdf": pdf_bytes, "name": stem}

files = st.session_state.get(FILES_KEY)
if files:
    st.success("Rapport généré à partir des résultats calculés dans cette session.")
    c1, c2 = st.columns(2)
    c1.download_button("Télécharger le rapport (HTML)", data=files["html"],
                       file_name=f"{files['name']}_rapport.html", mime="text/html", key="dl_rep_html")
    c2.download_button("Télécharger le rapport (PDF)", data=files["pdf"],
                       file_name=f"{files['name']}_rapport.pdf", mime="application/pdf", key="dl_rep_pdf")
    st.caption(
        "Le rapport HTML est autonome et s'ouvre dans un navigateur. Les conclusions doivent être relues : "
        "elles dépendent des hypothèses de chaque méthode."
    )