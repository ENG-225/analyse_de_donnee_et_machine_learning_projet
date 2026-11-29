"""Analyse des correspondances multiples : relations entre plusieurs variables catégorielles."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import factorial_charts as fc
from modules.acm import build_indicator, prepare_categorical, run_mca
from modules.acp import FactorialError
from modules.profiling import BOOLEAN, CATEGORICAL
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

MAX_POINTS = 3000
NO_COLOR = "(aucune)"

load_css()
sidebar_info()
require_dataset()

st.title("🧩 Analyse des correspondances multiples (ACM)")
st.caption("Étend l'AFC à plusieurs variables catégorielles : les individus et les modalités sont projetés sur les mêmes axes.")

df = get_working_df()
types, _ = cached_profile(df)
qual_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]

if len(qual_cols) < 2:
    st.info("Il faut au moins deux variables catégorielles dans votre fichier.")
    st.stop()

selected = st.multiselect(
    "Variables catégorielles à analyser (au moins deux)",
    qual_cols,
    default=qual_cols[:3],
    key="acm_vars",
)

try:
    sub, n_removed = prepare_categorical(df, selected)
    indicator, info = build_indicator(sub, selected)
    result = run_mca(indicator, info, sub.index)
except FactorialError as exc:
    st.error(str(exc))
    st.stop()

note = f" ({n_removed} observation(s) exclue(s) pour valeur manquante)" if n_removed else ""
st.write(f"Observations utilisées : **{result['n']}**{note}. Variables : **{result['q']}**, modalités : **{len(info)}**.")

st.subheader("1. Valeurs propres et inertie")
eig = pd.DataFrame({
    "Axe": result["axes"],
    "Valeur propre (λ)": result["eigenvalues"],
    "Inertie brute (%)": result["raw_pct"],
    "Inertie corrigée Benzécri (%)": result["benzecri_pct"],
})
eig["Cumul corrigé (%)"] = eig["Inertie corrigée Benzécri (%)"].cumsum()
st.dataframe(eig.round(3), hide_index=True)

st.plotly_chart(
    fc.scree_figure(result["benzecri_pct"], result["axes"], "Inertie corrigée (Benzécri) par axe"),
    key="acm_scree",
)
with st.expander("Pourquoi une correction de Benzécri ?"):
    st.markdown(
        "Avec plusieurs variables, les pourcentages bruts sous-estiment fortement la qualité réelle de la représentation. "
        "La correction de Benzécri recalcule les pourcentages à partir des valeurs propres supérieures à 1/Q "
        "(Q = nombre de variables). Elle donne des pourcentages plus réalistes : utilisez-la pour décider du nombre d'axes à interpréter."
    )

st.subheader("2. Carte des modalités")
axes = result["axes"]
a1, a2 = st.columns(2)
ax_x = a1.selectbox("Axe horizontal", axes, index=0, key="acm_ax_x")
ax_y = a2.selectbox("Axe vertical", axes, index=1, key="acm_ax_y")

mod_points = result["mod_coords"][[ax_x, ax_y]].reset_index()
st.plotly_chart(
    fc.scatter_figure(mod_points, ax_x, ax_y, "Projection des modalités", text="Libellé"),
    key="acm_mod_plot",
)
st.caption("Des modalités proches sont associées chez les mêmes individus. Les modalités éloignées de l'origine sont les plus discriminantes.")

st.subheader("3. Carte des individus")
color_col = st.selectbox("Colorer les individus par", [NO_COLOR] + selected, key="acm_color")
ind = result["ind_coords"][[ax_x, ax_y]].copy()
if color_col != NO_COLOR:
    ind[color_col] = sub.loc[ind.index, color_col]
if len(ind) > MAX_POINTS:
    ind = ind.sample(MAX_POINTS, random_state=42)
    st.caption(f"Affichage d'un échantillon aléatoire de {MAX_POINTS} individus.")
st.plotly_chart(
    fc.scatter_figure(ind, ax_x, ax_y, "Projection des individus",
                      color=None if color_col == NO_COLOR else color_col),
    key="acm_ind_plot",
)

st.subheader("4. Détail des modalités")
st.markdown("**Coordonnées des modalités**")
st.dataframe(result["mod_coords"].round(4))
st.markdown("**Contributions des modalités (%)**")
st.dataframe(result["mod_contrib"].round(2))
st.markdown("**Qualité de représentation des modalités (cos²)**")
st.dataframe(result["mod_cos2"].round(3))
with st.expander("Contributions des individus (500 premiers)"):
    st.dataframe(result["ind_contrib"].round(4).head(500))