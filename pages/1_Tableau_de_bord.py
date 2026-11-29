"""Tableau de bord récapitulatif du jeu de données actif."""
import plotly.express as px
import streamlit as st

from utils.cache import cached_dashboard, cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info


def fmt(value: int) -> str:
    """Formate un entier avec des espaces comme séparateurs de milliers."""
    return f"{value:,}".replace(",", " ")


load_css()
sidebar_info()
require_dataset()

st.title("📈 Tableau de bord")

df = get_working_df()
types, variables = cached_profile(df)
dash = cached_dashboard(df, types)

col1, col2, col3 = st.columns(3)
col1.metric("Observations", fmt(dash["n_lignes"]))
col2.metric("Variables", fmt(dash["n_colonnes"]))
col3.metric("Doublons", fmt(dash["doublons"]))

col4, col5, col6 = st.columns(3)
col4.metric("Valeurs manquantes", fmt(dash["manquantes_total"]))
col5.metric("% global de valeurs manquantes", f"{dash['pct_manquantes']} %")
col6.metric("Valeurs aberrantes", fmt(dash["aberrantes_total"]))

st.subheader("Répartition des types de variables")
repartition = dash["repartition_types"].rename_axis("Type").reset_index(name="Nombre")
fig = px.bar(repartition, x="Type", y="Nombre", text="Nombre", color="Type")
fig.update_layout(showlegend=False)
st.plotly_chart(fig)

st.subheader("Liste des variables")
st.dataframe(variables, hide_index=True)

st.subheader("Variables potentiellement inutiles")
flagged = variables[variables["Remarque"] != ""]
if flagged.empty:
    st.success("Aucune variable constante, vide ou identifiante n'a été détectée.")
else:
    st.warning(
        "Ces variables ont peu d'intérêt pour l'analyse : elles sont constantes, vides "
        "ou semblent être des identifiants."
    )
    st.dataframe(flagged[["Variable", "Remarque"]], hide_index=True)