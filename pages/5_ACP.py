"""Analyse en composantes principales : réduction de dimension sur les variables numériques."""
from __future__ import annotations

import streamlit as st

from modules import factorial_charts as fc
from modules.acp import FactorialError, eigen_table, prepare_numeric, run_pca
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

MAX_POINTS = 3000
NO_COLOR = "(aucune)"

load_css()
sidebar_info()
require_dataset()

st.title("🧭 Analyse en composantes principales (ACP)")
st.caption("Résume plusieurs variables numériques par un petit nombre de composantes non corrélées entre elles.")

df = get_working_df()
types, _ = cached_profile(df)
numeric_cols = [c for c in df.columns if types[c] == NUMERIC]
qualitative_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]

if len(numeric_cols) < 2:
    st.info(
        "Il faut au moins deux variables numériques dans votre fichier. "
        "Convertissez-les dans la page Nettoyage si nécessaire."
    )
    st.stop()

selected = st.multiselect(
    "Variables numériques à analyser", numeric_cols, default=numeric_cols, key="acp_vars"
)

try:
    data, n_removed = prepare_numeric(df, selected)
    result = run_pca(data)
except FactorialError as exc:
    st.error(str(exc))
    st.stop()

note = f" ({n_removed} observation(s) exclue(s) pour valeur manquante)" if n_removed else ""
st.write(f"Observations utilisées : **{len(data)}**{note}. Variables : **{len(selected)}**.")
st.caption("Les variables sont centrées et réduites automatiquement avant l'analyse.")

st.subheader("1. Valeurs propres et inertie")
st.dataframe(eigen_table(result).round(3), hide_index=True)
st.plotly_chart(
    fc.scree_figure(result.explained_pct, result.components, "Éboulis des valeurs propres"),
    key="acp_scree",
)
st.info(
    f"Critère de Kaiser : {result.kaiser_count} composante(s) ont une valeur propre supérieure à 1. "
    "Une règle complémentaire consiste à retenir les composantes qui expliquent ensemble environ 70 à 80 % de la variance."
)

st.subheader("2. Cercle des corrélations")
axes = result.components
c1, c2 = st.columns(2)
ax_x = c1.selectbox("Axe horizontal", axes, index=0, key="acp_ax_x")
ax_y = c2.selectbox("Axe vertical", axes, index=1, key="acp_ax_y")
st.plotly_chart(fc.correlation_circle_figure(result.loadings, ax_x, ax_y), key="acp_circle")
st.caption(
    "Une variable proche du bord du cercle est bien représentée sur ce plan. Deux variables proches "
    "sont positivement corrélées ; deux variables situées de part et d'autre de l'origine le sont négativement."
)

st.subheader("3. Carte des individus")
color_col = st.selectbox("Colorer les individus par", [NO_COLOR] + qualitative_cols, key="acp_color")
points = result.scores[[ax_x, ax_y]].copy()
if color_col != NO_COLOR:
    points[color_col] = df.loc[points.index, color_col].astype(str)
if len(points) > MAX_POINTS:
    points = points.sample(MAX_POINTS, random_state=42)
    st.caption(f"Affichage d'un échantillon aléatoire de {MAX_POINTS} individus.")
st.plotly_chart(
    fc.scatter_figure(points, ax_x, ax_y, "Projection des individus",
                      color=None if color_col == NO_COLOR else color_col),
    key="acp_scatter",
)

st.subheader("4. Qualité de représentation et contributions")
st.markdown("**Corrélations variables / composantes**")
st.dataframe(result.loadings.round(3))
st.markdown("**Qualité de représentation des variables (cos²)** : pour chaque variable, la somme sur toutes les composantes vaut 1.")
st.dataframe(result.variable_cos2.round(3))
st.markdown("**Contributions des variables à chaque composante (%)** : chaque colonne somme à 100.")
st.dataframe(result.variable_contrib.round(2))
with st.expander("Individus : qualité de représentation et contributions"):
    st.markdown("**Cos² des individus**")
    st.dataframe(result.individual_cos2.round(3).head(500))
    st.markdown("**Contributions des individus (%)**")
    st.dataframe(result.individual_contrib.round(3).head(500))
    st.caption("Affichage limité aux 500 premiers individus.")