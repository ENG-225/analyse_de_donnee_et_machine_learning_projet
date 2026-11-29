"""Analyse univariée : une variable à la fois, adaptée à son type.

- Variable numérique : statistiques descriptives, graphiques, tests de normalité.
- Variable catégorielle : tables de fréquences, diagrammes en barres et circulaires.

Toutes les listes de variables proviennent du fichier importé par l'utilisateur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import charts
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC, TEXT
from modules.univariate import (
    UnivariateError,
    interpret_kurtosis,
    interpret_skewness,
    normality_conclusion,
    numeric_values,
)
from utils.cache import cached_describe, cached_frequency, cached_normality, cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

PIE_MAX_MODALITIES = 8
CATEGORY_WARNING = 50
LARGE_SAMPLE_NOTE = 1000

NORMALITY_HELP = """
- **Hypothèse nulle (H0)** : la variable suit une loi normale, c'est-à-dire la « courbe en cloche ».
- **p-value** : probabilité d'observer un écart au moins aussi fort si H0 était vraie. Si elle est inférieure à 5 %, on rejette H0 au seuil de 5 %.
- **Statistique de test** : mesure de l'écart entre les données et la loi normale. Plus elle s'éloigne de la valeur attendue sous H0, plus l'écart est fort.
- **Shapiro-Wilk** : le test le plus courant pour les effectifs petits et moyens. Limité à 5 000 observations.
- **Lilliefors** : version du test de Kolmogorov-Smirnov adaptée au cas où la moyenne et l'écart-type sont estimés à partir des données.
- **Kolmogorov-Smirnov** : compare la variable à une loi normale dont vous fixez les paramètres à l'avance, à partir d'une référence extérieure.
- **D'Agostino-Pearson** : combine l'asymétrie et l'aplatissement. Nécessite au moins 8 observations.
- **Anderson-Darling** : compare la statistique à une valeur critique à 5 %, sans p-value directe.

Un test ne prouve jamais la normalité : un résultat non significatif signifie seulement qu'aucun écart n'a été détecté.
"""


def fmt_number(value, digits: int = 4) -> str:
    """Formate un nombre pour l'affichage en français."""
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return "non calculable" if np.isnan(value) else f"{value:.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}".replace(",", " ")
    return str(value)


def fmt_p_value(value) -> str:
    if value is None:
        return "—"
    if value < 0.0001:
        return "< 0,0001"
    return f"{value:.4f}"


# ----- Variable numérique -----

def render_numeric(df: pd.DataFrame, columns: list[str]) -> None:
    var = st.selectbox("Variable numérique", columns, key="uni_num_var")
    series = df[var]

    try:
        desc = cached_describe(series)
    except UnivariateError as exc:
        st.error(str(exc))
        return
    values = numeric_values(series)

    # 1. Statistiques descriptives
    st.subheader("1. Statistiques descriptives")
    table = pd.DataFrame({
        "Indicateur": list(desc.keys()),
        "Valeur": [fmt_number(v) for v in desc.values()],
    })
    st.dataframe(table, hide_index=True)

    st.markdown(f"**Asymétrie :** {interpret_skewness(desc[chr(67)+'oefficient d' + chr(39) + 'asymétrie'])}")
    st.markdown(
        f"**Aplatissement :** "
        f"{interpret_kurtosis(desc[chr(67)+'oefficient d' + chr(39) + 'aplatissement (excès)'])}"
    )
    if desc["Nombre de modes"] > 1:
        st.caption(
            "Plusieurs valeurs partagent la fréquence maximale : le mode affiché est la plus petite d'entre elles."
        )
    if desc["Valeurs distinctes"] == desc["Effectif"]:
        st.caption("Chaque valeur n'apparaît qu'une fois : le mode n'a pas de sens pratique pour cette variable.")

    # 2. Graphiques
    st.subheader("2. Graphiques")
    nbins = st.slider("Nombre de classes de l'histogramme", 5, 100, 30, key="uni_bins")
    show_ecdf = st.checkbox("Afficher aussi la fonction de répartition empirique", value=False, key="uni_ecdf")

    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.histogram_figure(values, var, nbins), key=f"uni_hist_{var}")
    c2.plotly_chart(charts.density_figure(values, var), key=f"uni_density_{var}")

    c3, c4 = st.columns(2)
    c3.plotly_chart(charts.boxplot_figure(values, var), key=f"uni_box_{var}")
    c4.plotly_chart(charts.violin_figure(values, var), key=f"uni_violin_{var}")

    c5, c6 = st.columns(2)
    c5.plotly_chart(charts.qq_figure(values, var), key=f"uni_qq_{var}")
    if show_ecdf:
        c6.plotly_chart(charts.ecdf_figure(values, var), key=f"uni_ecdf_{var}")

    # 3. Tests de normalité
    st.subheader("3. Tests de normalité")
    with st.expander("Comprendre les tests (hypothèses, p-value, seuil)"):
        st.markdown(NORMALITY_HELP)

    ref_choice = st.radio(
        "Loi de référence pour le test de Kolmogorov-Smirnov",
        ["Non utilisé", "Fixée par moi (moyenne et écart-type connus)"],
        key="uni_ref_choice",
    )
    ref_mu = ref_sigma = None
    if ref_choice.startswith("Fixée"):
        st.caption(
            "N'utilisez ces valeurs que si elles viennent d'une source extérieure aux données. "
            "Si vous voulez tester une loi normale estimée sur les données, le test de Lilliefors s'en charge déjà."
        )
        ref_mu = st.number_input("Moyenne de référence", value=0.0, key="uni_ref_mu")
        ref_sigma = st.number_input("Écart-type de référence", value=1.0, min_value=0.0001, key="uni_ref_sigma")

    tests = cached_normality(series, ref_mu, ref_sigma)
    rows = [{
        "Test": t["Test"],
        "Statistique": t["Statistique"] or "—",
        "Valeur": fmt_number(t["Valeur de la statistique"]),
        "p-value": fmt_p_value(t["p-value"]),
        "Décision (seuil 5 %)": t["Décision"],
        "Observations utilisées": fmt_number(t["Observations utilisées"]),
        "Remarque": t["Remarque"],
    } for t in tests]
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    for t in tests:
        if t["Applicable"]:
            st.markdown(f"- **{t['Test']}** : H0 = « {t['Hypothèse nulle (H0)']} ».")

    st.info(normality_conclusion(tests, len(values)))
    if len(values) > LARGE_SAMPLE_NOTE:
        st.caption(f"Effectif de {fmt_number(len(values))} observations : les tests sont sensibles aux petits écarts.")


# ----- Variable catégorielle -----

def render_categorical(df: pd.DataFrame, columns: list[str]) -> None:
    var = st.selectbox("Variable catégorielle", columns, key="uni_cat_var")
    series = df[var]

    n_levels = int(series.nunique(dropna=True))
    if n_levels > CATEGORY_WARNING:
        st.warning(
            f"Cette variable a {n_levels} modalités : les graphiques seront peu lisibles. "
            "Regroupez les modalités rares dans la page Nettoyage."
        )

    c1, c2, c3 = st.columns(3)
    include_missing = c1.checkbox("Inclure les valeurs manquantes", value=False, key="uni_cat_missing")
    sort_label = c2.radio(
        "Tri des modalités",
        ["Effectif décroissant", "Ordre alphabétique"],
        key="uni_cat_sort",
    )
    ordinal = c3.checkbox("Variable ordinale (effectifs cumulés)", value=False, key="uni_cat_ordinal")
    sort_by = "effectif" if sort_label.startswith("Effectif") else "modalite"

    try:
        full = cached_frequency(series, include_missing, sort_by, None)
    except UnivariateError as exc:
        st.error(str(exc))
        return

    options = full["Modalité"].tolist()
    selected = st.multiselect(
        "Modalités affichées",
        options,
        default=options,
        key=f"uni_cat_sel_{var}",
    )
    if not selected:
        st.info("Sélectionnez au moins une modalité.")
        return

    table = cached_frequency(series, include_missing, sort_by, tuple(selected))
    shown = ["Modalité", "Effectif", "Fréquence (%)"]
    if ordinal:
        shown += ["Effectif cumulé", "Fréquence cumulée (%)"]

    st.subheader("Table de fréquences")
    st.dataframe(table[shown], hide_index=True)
    st.caption("Les pourcentages sont calculés sur l'ensemble des observations, y compris si certaines modalités sont masquées.")

    st.plotly_chart(charts.bar_figure(table, var), key=f"uni_bar_{var}")
    if len(table) <= PIE_MAX_MODALITIES:
        st.plotly_chart(charts.pie_figure(table, var), key=f"uni_pie_{var}")
    else:
        st.info(f"Le diagramme circulaire n'est affiché que jusqu'à {PIE_MAX_MODALITIES} modalités.")


# ----- Mise en page -----

load_css()
sidebar_info()
require_dataset()

st.title("📊 Analyse univariée")
st.caption("Analysez une variable à la fois. Les options proposées dépendent du type détecté dans votre fichier.")

df = get_working_df()
types, _ = cached_profile(df)
numeric_cols = [c for c in df.columns if types[c] == NUMERIC]
categorical_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN, TEXT)]

tab_num, tab_cat = st.tabs(["Variable numérique", "Variable catégorielle"])

with tab_num:
    if numeric_cols:
        render_numeric(df, numeric_cols)
    else:
        st.info(
            "Aucune variable numérique n'a été détectée dans votre fichier. "
            "Si une variable devrait l'être, convertissez-la dans la page Nettoyage et préparation."
        )

with tab_cat:
    if categorical_cols:
        render_categorical(df, categorical_cols)
    else:
        st.info("Aucune variable catégorielle ou booléenne n'a été détectée dans votre fichier.")