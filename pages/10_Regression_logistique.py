"""Régression logistique binaire : paramétrage, inférence, performances et choix du seuil."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import logistic_model as lg
from modules import modeling_charts as mc
from modules.modeling_common import ModelingError
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

PENALTY_LABELS = {"aucune": "Aucune", "l2": "L2 (Ridge)", "l1": "L1 (Lasso)"}


def fmt_p(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return "< 0,0001" if value < 0.0001 else f"{value:.4f}"


load_css()
sidebar_info()
require_dataset()

st.title("🎯 Régression logistique binaire")
st.caption("Prédit la probabilité d'appartenir à la catégorie positive d'une variable cible à deux modalités.")

df = get_working_df()
types, _ = cached_profile(df)
numeric_all = [c for c in df.columns if types[c] == NUMERIC]
cat_all = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]

binary_cols = [
    c for c in df.columns
    if types[c] in (NUMERIC, CATEGORICAL, BOOLEAN) and df[c].dropna().nunique() == 2
]
if not binary_cols:
    st.info("Votre fichier ne contient aucune variable à deux modalités, nécessaire pour la régression logistique.")
    st.stop()

# Paramétrage
st.subheader("Paramétrage")
target = st.selectbox("Variable cible binaire", binary_cols, key="log_target")
levels = sorted(df[target].dropna().astype(str).unique())
positive = st.selectbox("Catégorie considérée comme positive", levels, key="log_positive")

explicative_num = st.multiselect(
    "Variables explicatives numériques",
    [c for c in numeric_all if c != target],
    key="log_num",
)
explicative_cat = st.multiselect(
    "Variables explicatives catégorielles",
    [c for c in cat_all if c != target],
    key="log_cat",
)

c1, c2, c3 = st.columns(3)
test_size = c1.slider("Proportion de test", 0.0, 0.5, 0.25, 0.05, key="log_test")
stratify = c2.checkbox("Stratifier le découpage sur la cible", value=True, key="log_strat")
threshold = c3.slider("Seuil de classification", 0.05, 0.95, lg.DEFAULT_THRESHOLD, 0.01, key="log_thr")

c4, c5 = st.columns(2)
penalty = c4.radio(
    "Régularisation",
    list(PENALTY_LABELS),
    format_func=lambda k: PENALTY_LABELS[k],
    horizontal=True,
    key="log_penalty",
)
C = c5.select_slider(
    "Force de régularisation C (inverse de la pénalité, sans effet sans régularisation)",
    options=[0.01, 0.1, 1.0, 10.0, 100.0],
    value=1.0,
    key="log_C",
)

if not (explicative_num or explicative_cat):
    st.info("Choisissez au moins une variable explicative.")
    st.stop()

try:
    res = lg.run_logistic(
        df, target, positive, explicative_num, explicative_cat,
        test_size, stratify, penalty, C, threshold,
    )
except ModelingError as exc:
    st.error(str(exc))
    st.stop()

# 1. Données
st.subheader("1. Données et équilibre des classes")
st.write(
    f"Entraînement : **{res['n_train']}** · test : **{res['n_test']}** · "
    f"évaluation sur : **{res['eval_label']}**"
)
share = res["positive_share"]
st.write(f"Proportion de la catégorie positive « {positive} » dans les données : **{share:.1%}**")
if share < 0.1 or share > 0.9:
    st.warning("Les classes sont très déséquilibrées : l'exactitude peut être trompeuse. Privilégiez la précision, le rappel et l'AUC.")
if res["removed"]:
    st.caption(f"{res['removed']} observation(s) exclue(s) car la cible est manquante.")
if test_size == 0:
    st.warning("Aucun découpage : les performances sont mesurées sur les données d'entraînement et seront optimistes.")

# 2. Résultats statistiques
st.subheader("2. Résultats statistiques")
if res["inference"] is None:
    st.info(
        f"Régularisation {PENALTY_LABELS[penalty]} appliquée : les p-values, erreurs standards et intervalles de confiance "
        "ne sont pas fournis pour ce type de modèle. Les coefficients ci-dessous sont sur l'échelle standardisée."
    )
    st.dataframe(res["regularized_coef"].round(4), hide_index=True)
else:
    inf = res["inference"]
    st.markdown("**Coefficients estimés (inférence statsmodels, entraînement)**")
    st.dataframe(inf["coef"].round(4))
    st.markdown("**Odds ratios et intervalles de confiance**")
    st.dataframe(inf["odds"].round(4))
    st.caption(
        "Un odds ratio supérieur à 1 augmente les chances d'être positif ; inférieur à 1, il les diminue. "
        "Pour une variable numérique, l'odds ratio porte sur une hausse d'une unité."
    )
    s = inf["summary"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Pseudo R² de McFadden", f"{s['Pseudo R² de McFadden']:.4f}")
    c2.metric("AIC", f"{s['AIC']:.2f}")
    c3.metric("p-value globale (test LR)", fmt_p(s["p-value globale (test LR)"]))
    if s["p-value globale (test LR)"] < 0.05:
        st.success("Le modèle est globalement significatif au seuil de 5 % (test du rapport de vraisemblance).")
    else:
        st.info("Le modèle n'est pas globalement significatif au seuil de 5 %.")

# 3. Performances
st.subheader("3. Évaluation prédictive au seuil choisi")
m = res["metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Exactitude", f"{m['Exactitude']:.3f}")
c2.metric("Précision", f"{m['Précision']:.3f}")
c3.metric("Rappel", f"{m['Rappel']:.3f}")
c4.metric("Spécificité", f"{m['Spécificité']:.3f}")
c5.metric("F1", f"{m['F1']:.3f}")

left, right = st.columns(2)
left.plotly_chart(mc.confusion_figure(m["VN"], m["FP"], m["FN"], m["VP"]), key="log_cm")
right.markdown("**Rapport de classification**")
right.dataframe(res["report"])

st.markdown("**Comparaison de l'AUC entraînement et évaluation** (un écart important signale un surapprentissage)")
st.write(f"AUC entraînement : **{res['auc_train']:.3f}** · AUC {res['eval_label']} : **{res['roc']['auc']:.3f}**")

# 4. Courbes
st.subheader("4. Courbes ROC et précision-rappel, calibration")
c1, c2 = st.columns(2)
roc = res["roc"]
point = (m["FP"] / (m["FP"] + m["VN"]) if (m["FP"] + m["VN"]) else 0.0, m["Rappel"])
c1.plotly_chart(mc.roc_figure(roc["fpr"], roc["tpr"], roc["auc"], point), key="log_roc")
pr = res["pr"]
c2.plotly_chart(mc.pr_figure(pr["recall"], pr["precision"], pr["ap"], pr["baseline"]), key="log_pr")
st.caption(f"Average precision (AP) = {pr['ap']:.3f}. Référence : une prédiction aléatoire vaut la proportion de positifs ({pr['baseline']:.3f}).")

if res["calibration"] is None:
    st.info("La courbe de calibration n'est pas calculable avec si peu d'observations.")
else:
    cal = res["calibration"]
    st.plotly_chart(mc.calibration_figure(cal["prob_pred"], cal["prob_true"]), key="log_cal")
    st.caption(
        f"Score de Brier = {cal['brier']:.4f} (plus il est bas, mieux c'est). Un modèle bien calibré suit la diagonale : "
        "une probabilité de 0,7 correspond alors à 70 % de positifs observés."
    )

# 5. Seuil
st.subheader("5. Impact du seuil de classification")
grid = res["grid"]
st.plotly_chart(mc.threshold_rates_figure(grid, threshold), key="log_thr_rates")
st.plotly_chart(mc.threshold_errors_figure(grid, threshold), key="log_thr_errors")
st.dataframe(grid.round(3), hide_index=True)
st.caption(
    "Baisser le seuil augmente le rappel (moins de faux négatifs) mais réduit la précision (plus de faux positifs). "
    "Le bon compromis dépend du coût relatif de chaque erreur."
)
youden = roc["youden_threshold"]
st.info(
    f"Seuil optimal selon l'indice de Youden : **{youden:.3f}** (indice J = {roc['youden_index']:.3f}). "
    "Ce seuil équilibre sensibilité et spécificité. Il n'est pertinent que si un faux positif et un faux négatif "
    "ont le même coût : sinon, choisissez le seuil manuellement."
)

# 6. Probabilités prédites
st.subheader("6. Probabilités prédites par observation")
st.dataframe(res["predictions"].head(500))
st.caption("Affichage des 500 premières observations. Le modèle a été entraîné sur la partie « entraînement » uniquement.")