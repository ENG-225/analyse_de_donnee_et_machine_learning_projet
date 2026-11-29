"""Aperçu interactif et diagnostic de la qualité des données."""
import math

import plotly.express as px
import streamlit as st

from modules.profiling import (
    BOOLEAN,
    CATEGORICAL,
    count_duplicates,
    duplicated_rows,
    missing_by_column,
)
from utils.cache import cached_outliers, cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

PAGE_SIZES = [10, 25, 50, 100]
NO_SORT = "(aucun)"


def filter_rows(df, query: str):
    """Conserve les observations contenant le texte recherché dans au moins une cellule."""
    if not query:
        return df
    mask = df.astype(str).apply(
        lambda col: col.str.contains(query, case=False, regex=False, na=False)
    ).any(axis=1)
    return df[mask]


load_css()
sidebar_info()
require_dataset()

st.title("🔎 Qualité des données")

df = get_working_df()
types, _ = cached_profile(df)

tab_apercu, tab_manquantes, tab_doublons, tab_aberrantes, tab_modalites = st.tabs(
    ["Aperçu des observations", "Valeurs manquantes", "Doublons", "Valeurs aberrantes", "Modalités"]
)

with tab_apercu:
    query = st.text_input("Rechercher dans les observations", placeholder="Texte à rechercher…")
    columns_shown = st.multiselect("Variables affichées", options=list(df.columns), default=list(df.columns))

    filtered = filter_rows(df, query)

    col_sort, col_order = st.columns(2)
    sort_col = col_sort.selectbox("Trier par", options=[NO_SORT] + list(df.columns))
    ascending = col_order.toggle("Ordre croissant", value=True)
    if sort_col != NO_SORT:
        filtered = filtered.sort_values(sort_col, ascending=ascending, na_position="last", kind="mergesort")

    col_size, col_page = st.columns(2)
    page_size = col_size.selectbox("Lignes par page", PAGE_SIZES, index=1)
    n_pages = max(1, math.ceil(len(filtered) / page_size))
    page = col_page.number_input("Page", min_value=1, max_value=n_pages, value=1, step=1)
    page = min(page, n_pages)

    start = (page - 1) * page_size
    st.caption(
        f"{len(filtered):,} observation(s) correspondant(s) sur {len(df):,}".replace(",", " ")
    )
    st.dataframe(filtered[columns_shown].iloc[start:start + page_size], hide_index=True)

with tab_manquantes:
    missing = missing_by_column(df)
    total_missing = int(missing["Valeurs manquantes"].sum())
    st.write(f"**Total de valeurs manquantes :** {total_missing:,}".replace(",", " "))

    with_missing = missing[missing["Valeurs manquantes"] > 0]
    if with_missing.empty:
        st.success("Aucune valeur manquante dans le jeu de données.")
    else:
        fig = px.bar(with_missing, x="Variable", y="Pourcentage (%)", title="Pourcentage de valeurs manquantes par variable")
        st.plotly_chart(fig)
    st.dataframe(missing, hide_index=True)

with tab_doublons:
    n_duplicates = count_duplicates(df)
    if n_duplicates == 0:
        st.success("Aucune ligne dupliquée n'a été détectée.")
    else:
        st.warning(f"{n_duplicates:,} ligne(s) dupliquée(s) détectée(s).".replace(",", " "))
        duplicates = duplicated_rows(df)
        st.caption("Ensemble des lignes appartenant à un groupe de doublons (500 premières lignes affichées).")
        st.dataframe(duplicates.head(500), hide_index=True)

with tab_aberrantes:
    outliers = cached_outliers(df, types)
    if outliers.empty:
        st.info("Aucune variable numérique à analyser.")
    else:
        st.caption(
            "Méthode de Tukey : une valeur est considérée comme aberrante si elle est située hors de "
            "[Q1 - 1,5 × IQR ; Q3 + 1,5 × IQR]. Il s'agit d'un signal à examiner, pas d'une erreur avérée."
        )
        st.dataframe(outliers, hide_index=True)
        choice = st.selectbox("Variable à visualiser", outliers["Variable"].tolist())
        fig = px.box(df, y=choice, points="outliers", title=f"Boîte à moustaches : {choice}")
        st.plotly_chart(fig)

with tab_modalites:
    categorical_cols = [col for col in df.columns if types[col] in (CATEGORICAL, BOOLEAN)]
    if not categorical_cols:
        st.info("Aucune variable catégorielle ou booléenne détectée.")
    else:
        col = st.selectbox("Variable catégorielle", categorical_cols)
        labels = df[col].astype(object).where(df[col].notna(), "(manquant)").astype(str)
        counts = labels.value_counts().rename_axis("Modalité").reset_index(name="Effectif")
        counts["Pourcentage (%)"] = (counts["Effectif"] / len(df) * 100).round(2)
        st.dataframe(counts.head(200), hide_index=True)
        if len(counts) > 1:
            fig = px.bar(counts.head(30), x="Modalité", y="Effectif", title=f"Répartition des modalités : {col}")
            st.plotly_chart(fig)