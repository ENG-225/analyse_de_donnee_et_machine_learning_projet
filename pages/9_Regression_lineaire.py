"""Régression linéaire classique : simple ou multiple, avec inférence, diagnostics et sélection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import linear_model as lm
from modules import modeling_charts as mc
from modules.modeling_common import ModelingError
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

SELECTION_LABELS = {
    "aucune": "Aucune (toutes les variables)",
    "forward": "Forward (ajout pas à pas)",
    "backward": "Backward (retrait pas à pas)",
    "stepwise": "Stepwise (ajout et retrait)",
}


def fmt_p(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return "< 0,0001" if value < 0.0001 else f"{value:.4f}"


load_css()
sidebar_info()
require_dataset()

st.title("📐 Régression linéaire classique")
st.caption("Modélise une variable numérique à partir de variables explicatives, avec inférence statistique et diagnostics.")

df = get_working_df()
types, _ = cached_profile(df)
numeric_all = [c for c in df.columns if types[c] == NUMERIC]
cat_all = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]

if not numeric_all:
    st.info("La régression linéaire nécessite une variable dépendante numérique. Convertissez-en une dans la page Nettoyage.")
    st.stop()

target = st.selectbox("Variable dépendante (à expliquer)", numeric_all, key="lin_target")
explicative_num = st.multiselect(
    "Variables explicatives numériques",
    [c for c in numeric_all if c != target],
    key="lin_num",
)
explicative_cat = st.multiselect(
    "Variables explicatives catégorielles",
    [c for c in cat_all if c != target],
    key="lin_cat",
)

c1, c2 = st.columns(2)
test_size = c1.slider("Proportion de test (0 = pas de découpage)", 0.0, 0.5, 0.0, 0.05, key="lin_test")
selection = c2.radio(
    "Sélection de variables",
    list(SELECTION_LABELS),
    format_func=lambda k: SELECTION_LABELS[k],
    key="lin_selection",
)

if not (explicative_num or explicative_cat):
    st.info("Choisissez au moins une variable explicative.")
    st.stop()

try:
    res = lm.run_linear(df, target, explicative_num, explicative_cat, test_size, selection)
except ModelingError as exc:
    st.error(str(exc))
    st.stop()

model = res["model"]
kind = "simple" if res["n_original_features"] == 1 else "multiple"
st.info(f"Type de problème : **régression linéaire {kind}** · variables retenues : **{len(res['selected'])}**")

# 1. Données
st.subheader("1. Données utilisées")
st.write(f"Observations d'entraînement : **{res['n_train']}** · de test : **{res['n_test']}**")
if res["removed"]:
    st.caption(f"{res['removed']} observation(s) exclue(s) car incomplète(s) sur la cible ou les explicatives.")
if test_size == 0:
    st.caption("Aucun découpage : les métriques d'inférence sont calculées sur toutes les observations.")

# 2. Coefficients
st.subheader("2. Coefficients estimés")
equation = f"{target} = {model.params.iloc[0]:.4f}"
for name, value in model.params.iloc[1:].items():
    sign = "+" if value >= 0 else "−"
    equation += f" {sign} {abs(value):.4f} × {name}"
st.markdown(f"**Équation estimée :** {equation}")
st.dataframe(res["coef"].round(4))
st.caption(
    "Pour une variable numérique, le coefficient indique la variation moyenne de la cible pour une hausse d'une unité, "
    "toutes choses égales par ailleurs. Pour une indicatrice, il compare la modalité à la modalité de référence."
)

# 3. Qualité et significativité
st.subheader("3. Qualité d'ajustement et significativité globale")
g = res["global"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("R²", f"{g['R²']:.4f}")
c2.metric("R² ajusté", f"{g['R²ajusté' if False else 'R² ajusté']:.4f}")
c3.metric("AIC", f"{g['AIC']:.2f}")
c4.metric("BIC", f"{g['BIC']:.2f}")
st.write(
    f"Statistique F = **{g['Statistique F']:.3f}** · p-value du test F = **{fmt_p(g['p-value du test F (significativité globale)'])}**"
)
if g["p-value du test F (significativité globale)"] < 0.05:
    st.success("Le modèle est globalement significatif au seuil de 5 % : au moins une variable explique la cible.")
else:
    st.info("Le modèle n'est pas globalement significatif au seuil de 5 %.")
st.caption("Le R² ajusté pénalise l'ajout de variables inutiles, il est donc préférable au R² pour comparer des modèles.")

# 4. Sélection de variables
st.subheader("4. Sélection de variables")
if res["steps"]:
    st.dataframe(pd.DataFrame(res["steps"]).round(3), hide_index=True)
    st.caption("Critère : AIC. Une variable est ajoutée ou retirée seulement si elle améliore l'AIC.")
else:
    st.info("Aucune étape de sélection : toutes les variables explicatives sont conservées."
            if selection == "aucune" else "La sélection n'a retenu aucune étape supplémentaire.")

# 5. Prédiction hors échantillon
st.subheader("5. Performance prédictive")
if res["predictive"] is None:
    st.info("Sélectionnez une proportion de test pour mesurer la performance sur des données non vues par le modèle.")
else:
    pm = res["predictive"]
    st.dataframe(pd.DataFrame([pm["metrics"]]).round(4), hide_index=True)
    st.plotly_chart(mc.actual_vs_predicted_figure(pm["y"], pm["pred"]), key="lin_pred_plot")
    st.caption("Plus les points sont proches de la diagonale, meilleure est la prédiction.")

# 6. Résidus
st.subheader("6. Analyse des résidus")
diag = res["diagnostics"]
c1, c2 = st.columns(2)
c1.plotly_chart(
    mc.residuals_vs_fitted_figure(diag["Valeur prédite"], diag["Résidu"]),
    key="lin_res_fitted",
)
c2.plotly_chart(
    mc.qq_figure(diag["Résidu studentisé"], "QQ-plot des résidus studentisés"),
    key="lin_qq",
)
st.caption(
    "Un bon modèle présente des résidus répartis au hasard autour de zéro, sans forme particulière, "
    "et dont les points suivent la droite du QQ-plot (normalité approchée)."
)
with st.expander("Table des résidus (500 premières observations)"):
    st.dataframe(diag.round(4).head(500))

# 7. Multicolinéarité
st.subheader("7. Multicolinéarité (VIF)")
vif = res["vif"]
if vif.empty:
    st.info("Le VIF nécessite au moins deux variables explicatives.")
else:
    st.dataframe(vif.round(3), hide_index=True)
    if (vif["VIF"] > lm.VIF_HIGH).any():
        st.warning("Certaines variables ont un VIF supérieur à 10 : elles sont fortement redondantes et leurs coefficients sont instables.")
    elif (vif["VIF"] > lm.VIF_MODERATE).any():
        st.info("Certaines variables ont un VIF entre 5 et 10 : surveillez leur interprétation.")
    else:
        st.success("Aucune multicolinéarité préoccupante (VIF inférieurs à 5).")
    st.caption("Pour les variables catégorielles, le VIF est calculé par indicatrice.")

# 8. Observations influentes
st.subheader("8. Observations influentes (distance de Cook)")
threshold = lm.cook_threshold(int(g["Observations"]))
st.plotly_chart(
    mc.cook_figure(diag["Distance de Cook"].to_numpy(), threshold, diag.index),
    key="lin_cook",
)
influential = diag[diag["Distance de Cook"] > threshold]
if influential.empty:
    st.success(f"Aucune observation ne dépasse le seuil 4/n = {threshold:.4f}.")
else:
    st.warning(
        f"{len(influential)} observation(s) dépassent le seuil 4/n = {threshold:.4f}. "
        "Vérifiez-les : leur retrait modifierait sensiblement les coefficients."
    )
    st.dataframe(influential.round(4))

# 9. Interprétation
st.subheader("9. Lecture des résultats")
significant = res["coef"].drop(index="const", errors="ignore")
significant = significant[significant["p-value"] < 0.05]
if significant.empty:
    st.info("Aucun coefficient n'est significatif au seuil de 5 %.")
else:
    names = ", ".join(f"« {name} »" for name in significant.index)
    st.write(f"Coefficients significatifs au seuil de 5 % : {names}.")
st.caption(
    "Une régression mesure une association, pas une causalité. Vérifiez les hypothèses (linéarité, indépendance, "
    "homoscédasticité, normalité des résidus) avant d'interpréter les p-values."
)