"""Machine Learning : configuration, réglage, validation croisée, comparaison et interprétation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, roc_curve

from modules import ml_charts as mlc
from modules import modeling_charts as mc
from modules.ml_common import (
    CLASSIFICATION,
    DEFAULT_PARAMS,
    MODELS_BY_PROBLEM,
    REGRESSION,
    SEARCH_SPACE,
    SEED,
    ModelingError,
    detect_problem,
    run_ml,
    scoring_options,
    shap_global_and_local,
)
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

STATE_KEY = "ml_output"
MAX_FOLDS = 10
MAX_TEST_ROWS_SHOWN = 500


def params_gradient_boosting(prefix: str) -> dict:
    d = DEFAULT_PARAMS["gradient_boosting"]
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    return {
        "n_estimators": c1.slider("n_estimators", 10, 500, d["n_estimators"], 10, key=f"{prefix}_ne"),
        "learning_rate": c2.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2, 0.3], d["learning_rate"], key=f"{prefix}_lr"),
        "max_depth": c3.slider("max_depth (profondeur)", 1, 10, d["max_depth"], key=f"{prefix}_md"),
        "min_samples_split": c4.slider("min_samples_split", 2, 20, d["min_samples_split"], key=f"{prefix}_mss"),
        "min_samples_leaf": c5.slider("min_samples_leaf", 1, 20, d["min_samples_leaf"], key=f"{prefix}_msl"),
        "subsample": c6.select_slider("subsample (fraction)", [0.5, 0.7, 0.8, 1.0], d["subsample"], key=f"{prefix}_ss"),
    }


def params_random_forest(prefix: str, seed: int) -> dict:
    d = DEFAULT_PARAMS["random_forest"]
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    depth = c2.slider("max_depth (0 = illimitée)", 0, 30, 0, key=f"{prefix}_md")
    feature_labels = {"sqrt": "√ variables", "log2": "log2 variables", "all": "toutes les variables"}
    max_features = c5.selectbox("max_features", list(feature_labels), format_func=lambda k: feature_labels[k],
                                key=f"{prefix}_mf")
    return {
        "n_estimators": c1.slider("n_estimators", 50, 500, d["n_estimators"], 50, key=f"{prefix}_ne"),
        "max_depth": None if depth == 0 else depth,
        "min_samples_split": c3.slider("min_samples_split", 2, 20, d["min_samples_split"], key=f"{prefix}_mss"),
        "min_samples_leaf": c4.slider("min_samples_leaf", 1, 20, d["min_samples_leaf"], key=f"{prefix}_msl"),
        "max_features": None if max_features == "all" else max_features,
        "bootstrap": c6.checkbox("Bootstrap (échantillonnage)", value=d["bootstrap"], key=f"{prefix}_bs")
        if False else st.checkbox("Bootstrap (échantillonnage avec remise)", value=d["bootstrap"], key=f"{prefix}_bs"),
        "random_state": int(st.number_input("random_state (graine)", value=seed, step=1, key=f"{prefix}_rs")),
    }


def params_elasticnet(prefix: str) -> dict:
    d = DEFAULT_PARAMS["elasticnet"]
    st.caption(
        "ElasticNet combine les pénalités L1 (qui peuvent annuler des coefficients) et L2 (qui les réduisent). "
        "Les variables sont standardisées automatiquement."
    )
    c1, c2, c3, c4 = st.columns(4)
    return {
        "alpha": c1.select_slider("alpha (force)", [0.001, 0.01, 0.1, 1.0, 10.0], d["alpha"], key=f"{prefix}_a"),
        "l1_ratio": c2.slider("l1_ratio (0 = Ridge, 1 = Lasso)", 0.0, 1.0, d["l1_ratio"], 0.05, key=f"{prefix}_l1"),
        "max_iter": int(c3.number_input("max_iter", 100, 100000, d["max_iter"], step=100, key=f"{prefix}_mi")),
        "tol": c4.select_slider("tol (tolérance)", [1e-6, 1e-5, 1e-4, 1e-3], d["tol"], key=f"{prefix}_tol"),
    }


def params_logistic(prefix: str) -> dict:
    c1, _ = st.columns(2)
    return {"C": c1.select_slider("C (inverse de la régularisation)", [0.01, 0.1, 1.0, 10.0, 100.0],
                                  DEFAULT_PARAMS["logistic"]["C"], key=f"{prefix}_c")}


PARAM_FORMS = {
    "gradient_boosting": params_gradient_boosting,
    "random_forest": params_random_forest,
    "elasticnet": params_elasticnet,
    "logistic": params_logistic,
}


def show_model_details(result: dict, out: dict) -> None:
    st.markdown("**Performances sur le jeu de test (vérification finale)**")
    st.dataframe(pd.DataFrame([result["test_metrics"]]).round(4), hide_index=True)
    st.markdown("**Hyperparamètres utilisés**")
    st.write(result["best_params"])
    if result["n_candidates"] > 1:
        st.caption(f"Réglage : {result['n_candidates']} combinaison(s) évaluée(s) par validation croisée.")

    if out["problem"] == REGRESSION:
        y = result["y_te"]
        pred = result["pred"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(mc.actual_vs_predicted_figure(y, pred), key=f"ml_avp_{result['name']}")
        c2.plotly_chart(mc.residuals_vs_fitted_figure(pred, y - pred), key=f"ml_res_{result['name']}")
    else:
        proba = result["proba"]
        pred = result["pred"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(mlc.confusion_matrix_figure(result["y_te"], pred, out["classes"]),
                        key=f"ml_cm_{result['name']}")
        if out["n_classes"] == 2:
            fpr, tpr, _ = roc_curve(result["y_te"], proba[:, 1])
            c2.plotly_chart(mc.roc_figure(fpr, tpr, result["test_metrics"]["ROC-AUC"]),
                            key=f"ml_roc_{result['name']}")
        st.markdown("**Rapport de classification**")
        report = classification_report(result["y_te"], pred, target_names=out["classes"], zero_division=0)
        st.code(report)

    st.markdown("**Importance des variables (permutation, variables d'origine)**")
    perm = result["importance_perm"]
    st.plotly_chart(
        mlc.importance_figure(perm, "Variable", "Baisse moyenne du score",
                              "Importance par permutation"),
        key=f"ml_perm_{result['name']}",
    )
    st.dataframe(perm.round(4), hide_index=True)
    st.caption(
        "Une baisse du score élevée signifie que le modèle dépend de cette variable pour prédire. "
        "Cela ne démontre pas une relation causale."
    )

    intrinsic = result["importance_intrinsic"]
    if intrinsic is not None:
        with st.expander("Importance intrinsèque au modèle (variables transformées)"):
            label = intrinsic.columns[1]
            st.dataframe(intrinsic.round(4), hide_index=True)
            st.caption(f"Mesure : {label}.")


# ----- Mise en page -----

load_css()
sidebar_info()
require_dataset()

st.title("🤖 Machine Learning")
st.caption("Entraîne, réglage, validation croisée et comparaison de modèles scikit-learn.")

df = get_working_df()
types, _ = cached_profile(df)

st.subheader("1. Problème et variables")
target = st.selectbox("Variable cible", list(df.columns), key="ml_target")
auto_problem = detect_problem(df[target])
problem_label = st.radio(
    "Type de problème",
    ["Régression", "Classification"],
    index=0 if auto_problem == REGRESSION else 1,
    horizontal=True,
    key="ml_problem_type",
    help="Détection automatique : " + ("régression" if auto_problem == REGRESSION else "classification") + ".",
)
problem = REGRESSION if problem_label == "Régression" else CLASSIFICATION

if problem == REGRESSION and not pd.api.types.is_numeric_dtype(pd.to_numeric(df[target], errors="coerce")):
    st.error("La régression exige une cible numérique. Choisissez la classification ou convertissez la variable.")
    st.stop()

numeric_cols = [c for c in df.columns if types[c] == NUMERIC and c != target]
cat_cols = [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN) and c != target]
num_selected = st.multiselect("Variables explicatives numériques", numeric_cols, default=numeric_cols, key="ml_num")
cat_selected = st.multiselect("Variables explicatives catégorielles", cat_cols, key="ml_cat")

order_options = ["(aucune : observations indépendantes)"] + [c for c in df.columns if c != target]
order_choice = st.selectbox(
    "Données chronologiques ? Colonne de temps (optionnel)",
    order_options,
    key="ml_order",
    help="Si vous choisissez une colonne de date ou de temps, le test contient la fin de la série "
         "et la validation croisée respecte l'ordre chronologique.",
)
order_col = None if order_choice.startswith("(aucune") else order_choice

st.subheader("2. Découpage et validation")
c1, c2, c3, c4 = st.columns(4)
test_size = c1.slider("Proportion de test", 0.1, 0.4, 0.2, 0.05, key="ml_test")
n_splits = c2.slider("Nombre de plis (K)", 2, MAX_FOLDS, 5, key="ml_k")
seed = int(c3.number_input("Graine aléatoire", value=SEED, step=1, key="ml_seed"))
stratify = c4.checkbox("Stratifier (classification)", value=True, key="ml_strat",
                       disabled=problem == REGRESSION or order_col is not None)

n_classes = int(df[target].dropna().astype(str).nunique()) if problem == CLASSIFICATION else 0
metric_options = scoring_options(problem, n_classes)
metric = st.selectbox(
    "Métrique à optimiser",
    list(metric_options),
    format_func=lambda k: metric_options[k][0],
    key="ml_metric",
)
if problem == CLASSIFICATION and n_classes > 2:
    st.caption("Classification multiclasse : précision, rappel et F1 sont des moyennes macro.")

st.subheader("3. Modèles et hyperparamètres")
available = MODELS_BY_PROBLEM[problem]
if problem == REGRESSION:
    st.caption("ElasticNet est proposé pour une cible numérique. Pour une cible catégorielle, utilisez la régression logistique.")
models = st.multiselect(
    "Modèles à comparer",
    list(available),
    default=list(available),
    format_func=lambda k: available[k],
    key="ml_models",
)

tune = st.checkbox(
    "Optimiser les hyperparamètres (GridSearchCV, ou RandomizedSearchCV si la grille est grande)",
    value=False,
    key="ml_tune",
)
if tune:
    st.caption(
        "Grilles de recherche utilisées : "
        + " ; ".join(f"{available[m]} : {SEARCH_SPACE[m]}" for m in models)
    )

params_by_model = {}
for name in models:
    with st.expander(f"Paramètres : {available[name]}", expanded=False):
        params_by_model[name] = PARAM_FORMS[name](f"ml_{name}") if name != "random_forest" \
            else PARAM_FORMS[name](f"ml_{name}", seed)

if st.button("Lancer l'entraînement et la comparaison", type="primary", key="ml_run"):
    if not (num_selected or cat_selected):
        st.error("Choisissez au moins une variable explicative.")
    else:
        try:
            st.session_state[STATE_KEY] = run_ml(
                df, target, num_selected, cat_selected, problem, models, params_by_model,
                tune=tune, search_metric=metric, test_size=test_size, n_splits=n_splits,
                seed=seed, stratify=stratify, order_col=order_col,
            )
        except ModelingError as exc:
            st.error(str(exc))
            st.session_state[STATE_KEY] = None

out = st.session_state.get(STATE_KEY)
if not out:
    st.info("Configurez le problème puis lancez l'entraînement.")
    st.stop()

st.subheader("4. Données utilisées")
st.write(f"Entraînement : **{out['n_train']}** · test : **{out['n_test']}** · plis de validation : **{n_splits}**")
if out["removed"]:
    st.caption(f"{out['removed']} observation(s) exclue(s) car la cible est manquante.")
if out["dropped"]:
    st.warning(f"Variables constantes écartées : {', '.join(out['dropped'])}.")
if out["classes"]:
    st.write(f"Classes : {', '.join(out['classes'])}")

st.subheader("5. Comparaison des modèles")
comp = out["comparison"]
st.dataframe(comp.round(4), hide_index=True)
cv_column = [c for c in comp.columns if c.startswith("CV ") and "écart" not in c][0]
st.plotly_chart(mlc.comparison_figure(comp, cv_column, f"Validation croisée : {out['metric_label']}"),
                key="ml_comp_plot")
st.caption(
    "Le classement repose sur la validation croisée de l'entraînement. Les métriques du jeu de test servent "
    "uniquement à vérifier la performance finale."
)

best = out["best"]
st.success(
    f"Meilleur modèle selon la validation croisée : **{best['label']}** "
    f"({out['metric_label']} moyen = {best['cv_mean_display']:.4f}, écart-type = {best['cv_std']:.4f})."
)
if out["problem"] == REGRESSION:
    st.info("Pour la régression, un RMSE plus faible indique généralement de meilleures prédictions sur les données évaluées.")
else:
    st.info(
        "Pour la classification, choisissez la métrique selon votre objectif : rappel si les faux négatifs coûtent cher, "
        "précision si les faux positifs coûtent cher, et tenez compte du déséquilibre des classes."
    )

st.subheader("6. Détail par modèle")
tabs = st.tabs([r["label"] for r in out["results"]])
for tab, result in zip(tabs, out["results"]):
    with tab:
        show_model_details(result, out)

st.subheader("7. Interprétation avancée (SHAP, facultatif)")
with st.expander("Explications SHAP du meilleur modèle"):
    sample_X = None
    try:
        from modules.ml_common import prepare_ml_data  # noqa: F401
    except ImportError:
        pass
    shap_result = None
    try:
        import shap  # noqa: F401
        shap_installed = True
    except ImportError:
        shap_installed = False
    if not shap_installed:
        st.info(
            "SHAP n'est pas installé. Pour l'activer, exécutez dans le terminal : "
            "`.venv\\Scripts\\python.exe -m pip install shap`."
        )
    else:
        X_source = df[out["numeric"] + out["categorical"]].iloc[: MAX_TEST_ROWS_SHOWN]
        shap_result = shap_global_and_local(best["pipe"], X_source)
        if shap_result is None:
            st.warning("SHAP n'est pas disponible pour ce modèle ou ces données.")
        else:
            st.markdown("**Importance globale moyenne (|SHAP|)**")
            st.dataframe(shap_result["global"].round(4), hide_index=True)
            st.markdown("**Contributions pour la première observation**")
            st.dataframe(shap_result["local"].round(4), hide_index=True)
    st.caption(
        "Les valeurs SHAP décrivent la contribution de chaque variable aux prédictions du modèle. "
        "Elles ne démontrent pas une relation causale."
    )