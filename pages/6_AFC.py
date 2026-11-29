"""Analyse factorielle des correspondances : lien entre deux variables catégorielles."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import factorial_charts as fc
from modules.acp import FactorialError
from modules.afc import EXPECTED_WARNING_PCT, expected_warning, prepare_contingency, run_afc
from modules.profiling import BOOLEAN, CATEGORICAL
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

load_css()
sidebar_info()
require_dataset()

st.title("🔗 Analyse factorielle des correspondances (AFC)")
st.caption("Étudie le lien entre deux variables catégorielles et représente leurs modalités sur un même graphique.")

df = get_working_df()
types, _ = cached_profile(df)
qual_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]

if len(qual_cols) < 2:
    st.info("Il faut au moins deux variables catégorielles dans votre fichier.")
    st.stop()

c1, c2 = st.columns(2)
row_var = c1.selectbox("Variable en lignes", qual_cols, index=0, key="afc_row")
col_var = c2.selectbox("Variable en colonnes", qual_cols, index=1, key="afc_col")

try:
    table = prepare_contingency(df, row_var, col_var)
    result = run_afc(table)
except FactorialError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("1. Tableau de contingence")
with_totals = table.copy()
with_totals["Total"] = table.sum(axis=1)
with_totals.loc["Total"] = with_totals.sum()
st.dataframe(with_totals)

st.subheader("2. Test du khi-deux d'indépendance")
p_text = "< 0,0001" if result["p_value"] < 0.0001 else f"{result['p_value']:.4f}"
st.write(
    f"Observations : **{result['n']}** · Khi-deux : **{result['chi2']:.3f}** · "
    f"ddl : **{result['dof']}** · p-value : **{p_text}**"
)
if result["p_value"] < 0.05:
    st.success(
        "Dépendance significative au seuil de 5 % : les deux variables sont liées. "
        "L'AFC indique quelles modalités se rapprochent."
    )
else:
    st.warning(
        "Aucune dépendance significative au seuil de 5 % : les modalités sont peu différenciées, "
        "l'interprétation de l'AFC est donc limitée."
    )

low_pct, min_expected = expected_warning(table)
if low_pct > EXPECTED_WARNING_PCT:
    st.warning(
        f"{low_pct:.0f} % des cases ont un effectif théorique inférieur à 5 (minimum : {min_expected:.2f}). "
        "Le test du khi-deux est alors peu fiable : regroupez les modalités rares."
    )

st.subheader("3. Inertie expliquée par axe")
st.plotly_chart(
    fc.scree_figure(result["explained_pct"], result["axes"], "Inertie expliquée par axe"),
    key="afc_scree",
)
st.caption(f"Inertie totale = khi-deux / effectif total = {result['inertia']:.4f}.")

st.subheader("4. Carte des modalités")
axes = result["axes"]
a1, a2 = st.columns(2)
ax_x = a1.selectbox("Axe horizontal", axes, index=0, key="afc_ax_x")
ax_y = a2.selectbox("Axe vertical", axes, index=1, key="afc_ax_y")
st.plotly_chart(
    fc.biplot_figure(result["row_coords"], result["col_coords"], ax_x, ax_y,
                     f"Carte factorielle : {row_var} × {col_var}"),
    key="afc_biplot",
)
st.caption(
    "Deux modalités proches sont associées plus fortement que la moyenne. Une modalité de lignes proche "
    "d'une modalité de colonnes indique une attirance particulière entre elles."
)

st.subheader("5. Détail des modalités")
st.markdown(f"**Profils lignes** (distribution de « {col_var} » pour chaque modalité de « {row_var} »)")
st.dataframe(result["row_profiles"].round(4))
st.markdown(f"**Profils colonnes** (distribution de « {row_var} » pour chaque modalité de « {col_var} »)")
st.dataframe(result["col_profiles"].round(4))

with st.expander("Contributions et qualité de représentation"):
    st.markdown("**Contributions des lignes (%)**")
    st.dataframe(result["row_contrib"].round(2))
    st.markdown("**Contributions des colonnes (%)**")
    st.dataframe(result["col_contrib"].round(2))
    st.markdown("**Cos² des lignes**")
    st.dataframe(result["row_cos2"].round(3))
    st.markdown("**Cos² des colonnes**")
    st.dataframe(result["col_cos2"].round(3))