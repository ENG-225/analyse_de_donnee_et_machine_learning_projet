"""Nettoyage et préparation interactifs des données.

Chaque transformation peut être prévisualisée avant d'être appliquée. Les données
d'origine sont conservées : une étape peut être annulée, ou toutes réinitialisées.
"""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from modules import cleaning as cl
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC, count_duplicates
from utils.cache import cached_profile
from utils.state import (
    commit_transformation,
    get_history,
    get_original_df,
    get_working_df,
    reset_to_original,
    undo_last_step,
)
from utils.ui import load_css, require_dataset, sidebar_info

logger = logging.getLogger(__name__)


def parse_mapping(text: str) -> dict[str, str]:
    """Lit des correspondances « ancienne = nouvelle », une par ligne."""
    mapping: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if "=" not in line:
            raise cl.CleaningError(
                f"Ligne invalide : « {line.strip()} ». Utilisez le format ancienne = nouvelle."
            )
        old, new = (part.strip() for part in line.split("=", 1))
        if not old or not new:
            raise cl.CleaningError(f"Ligne incomplète : « {line.strip()} ».")
        mapping[old] = new
    return mapping


def show_comparison(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Indicateurs avant/après, détail par variable et aperçu du résultat."""
    st.markdown("**Comparaison avant / après**")
    st.dataframe(cl.summary_comparison(before, after), hide_index=True)
    with st.expander("Détail par variable"):
        st.dataframe(cl.column_changes(before, after), hide_index=True)
    st.markdown("**Aperçu du résultat**")
    st.dataframe(after.head(10), hide_index=True)


def run_step(key: str, compute) -> None:
    """Boutons Prévisualiser et Appliquer pour une transformation.

    `compute` reçoit le DataFrame de travail et retourne (nouveau_df, message).
    """
    col_prev, col_apply = st.columns(2)
    preview = col_prev.button("Prévisualiser", key=f"prev_{key}")
    apply = col_apply.button("Appliquer", key=f"apply_{key}", type="primary")
    if not (preview or apply):
        return

    current = get_working_df()
    try:
        new_df, message = compute(current)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Échec de la transformation %s", key)
        st.error("L'opération n'a pas pu être réalisée. Vérifiez les paramètres choisis.")
        return

    if apply:
        commit_transformation(new_df, message)
        st.session_state["message_flash"] = message
        st.rerun()

    st.info(f"Aperçu : {message}")
    show_comparison(current, new_df)


# ----- Mise en page -----

load_css()
sidebar_info()
require_dataset()

with st.sidebar:
    st.markdown("### Actions")
    has_history = bool(get_history())
    if st.button("Annuler la dernière étape", disabled=not has_history, key="undo"):
        undo_last_step()
        st.rerun()
    if st.button("Revenir aux données originales", disabled=not has_history, key="reset"):
        reset_to_original()
        st.rerun()

st.title("🧹 Nettoyage et préparation")
flash = st.session_state.pop("message_flash", None)
if flash:
    st.success(f"Transformation appliquée : {flash}")
st.caption("Prévisualisez chaque action avant de l'appliquer. Les données d'origine restent accessibles.")

df = get_working_df()
types, _ = cached_profile(df)
columns = list(df.columns)
numeric = [c for c in columns if types[c] == NUMERIC]
categorical = [c for c in columns if types[c] in (CATEGORICAL, BOOLEAN)]

tab_lignes, tab_manq, tab_types, tab_echelle, tab_encodage, tab_noms, tab_formules, tab_transfo, tab_hist = st.tabs([
    "Lignes et doublons",
    "Valeurs manquantes",
    "Types et aberrations",
    "Mise à l'échelle",
    "Encodage",
    "Noms et modalités",
    "Formules",
    "Log et Box-Cox",
    "Historique",
])

with tab_lignes:
    st.subheader("Doublons")
    st.write(f"Doublons détectés : **{count_duplicates(df)}**")
    run_step("doublons", lambda d: cl.remove_duplicates(d))

    st.subheader("Supprimer des variables")
    drop_cols = st.multiselect("Variables à supprimer", columns, key="drop_cols")
    run_step("drop_cols", lambda d: cl.drop_columns(d, drop_cols))

    st.subheader("Supprimer les observations incomplètes")
    rows_cols = st.multiselect("Variables à contrôler", columns, key="rows_missing_cols")
    run_step("rows_missing", lambda d: cl.drop_rows_with_missing(d, rows_cols))

with tab_manq:
    missing = df.isna().sum()
    st.write(f"Valeurs manquantes au total : **{int(missing.sum())}**")
    st.dataframe(
        pd.DataFrame({
            "Variable": missing.index,
            "Manquantes": missing.values,
            "% manquantes": (missing.values / len(df) * 100).round(2),
        }),
        hide_index=True,
    )

    st.subheader("Supprimer les variables trop incomplètes")
    threshold = st.slider("Seuil de valeurs manquantes (%)", 0, 100, 50, key="missing_threshold")
    run_step("drop_missing_cols", lambda d: cl.drop_columns_above_missing_ratio(d, threshold))

    st.subheader("Imputation par moyenne, médiane ou mode")
    impute_cols = st.multiselect("Variables à imputer", columns, key="impute_cols")
    strategy = st.radio("Méthode", list(cl.IMPUTATION_STRATEGIES), horizontal=True, key="impute_strategy")
    st.caption("La moyenne et la médiane ne s'appliquent qu'aux variables numériques. Le mode s'applique à toutes.")
    run_step("impute", lambda d: cl.impute_missing(d, impute_cols, strategy))

    st.subheader("Imputation KNN")
    knn_cols = st.multiselect("Variables numériques", numeric, key="knn_cols")
    k = st.slider("Nombre de voisins", 1, 20, 5, key="knn_k")
    run_step("knn", lambda d: cl.impute_knn(d, knn_cols, k))

    st.subheader("Remplacer par une valeur fixe")
    fill_col = st.selectbox("Variable", columns, key="fill_col")
    fill_value = st.text_input("Valeur de remplacement", key="fill_value")
    run_step("fill", lambda d: cl.replace_missing_with_value(d, [fill_col], fill_value))

with tab_types:
    st.subheader("Conversion de type")
    conv_col = st.selectbox("Variable à convertir", columns, key="conv_col")
    target = st.selectbox("Nouveau type", list(cl.TARGET_TYPES), key="conv_target")
    run_step("convert", lambda d: cl.convert_type(d, conv_col, target))

    st.subheader("Valeurs aberrantes")
    if numeric:
        out_col = st.selectbox("Variable numérique", numeric, key="out_col")
        out_method = st.radio("Traitement", list(cl.OUTLIER_METHODS), horizontal=True, key="out_method")
        st.caption(
            "Méthode de Tukey : valeurs hors de [Q1 - 1,5 × IQR ; Q3 + 1,5 × IQR]. "
            "La suppression retire la ligne entière, pour toutes les variables."
        )
        run_step("outliers", lambda d: cl.handle_outliers(d, out_col, out_method))
    else:
        st.info("Aucune variable numérique disponible.")

with tab_echelle:
    if numeric:
        scale_cols = st.multiselect("Variables numériques", numeric, key="scale_cols")
        scale_method = st.radio(
            "Méthode",
            ["Standardisation (z-score)", "Normalisation (min-max)"],
            horizontal=True,
            key="scale_method",
        )
        run_step(
            "scale",
            lambda d: cl.standardize(d, scale_cols)
            if scale_method.startswith("Standard")
            else cl.normalize(d, scale_cols),
        )
    else:
        st.info("Aucune variable numérique disponible.")

with tab_encodage:
    st.subheader("Encodage One-Hot")
    oh_cols = st.multiselect("Variables à encoder", columns, key="oh_cols")
    keep_original = st.checkbox("Conserver la variable d'origine", value=False, key="oh_keep")
    run_step("onehot", lambda d: cl.encode_onehot(d, oh_cols, drop_original=not keep_original))

    st.subheader("Encodage ordinal")
    ord_col = st.selectbox("Variable", columns, key="ord_col")
    ord_text = st.text_input(
        "Modalités dans l'ordre croissant, séparées par des virgules",
        placeholder="faible, moyen, élevé",
        key="ord_text",
    )
    run_step("ordinal", lambda d: cl.encode_ordinal(d, ord_col, ord_text.split(",")))

with tab_noms:
    st.subheader("Renommer une variable")
    old_name = st.selectbox("Variable", columns, key="ren_old")
    new_name = st.text_input("Nouveau nom", key="ren_new")
    run_step("rename", lambda d: cl.rename_columns(d, {old_name: new_name}))

    st.subheader("Recoder les modalités")
    rec_col = st.selectbox("Variable catégorielle", categorical or columns, key="rec_col")
    rec_text = st.text_area(
        "Correspondances, une par ligne",
        placeholder="Homme = H\nFemme = F",
        key="rec_text",
    )
    run_step("recode", lambda d: cl.recode_modalities(d, rec_col, parse_mapping(rec_text)))

with tab_formules:
    st.markdown(
        "Écrivez une formule avec les noms de variables, par exemple "
        "`salaire / age`, `log(salaire + 1)` ou `(taille - moyenne) ** 2`."
    )
    st.caption(
        "Fonctions autorisées : log, log10, sqrt, exp, abs. Les noms de variables ne doivent pas contenir "
        "d'espaces : renommez-les d'abord si nécessaire."
    )
    new_var = st.text_input("Nom de la nouvelle variable", key="f_name")
    formula = st.text_input("Formule", key="f_formula")
    run_step("formula", lambda d: cl.create_variable_from_formula(d, new_var, formula))

with tab_transfo:
    st.subheader("Transformation logarithmique")
    if numeric:
        log_cols = st.multiselect("Variables numériques", numeric, key="log_cols")
        log_method = st.radio(
            "Méthode",
            list(cl.LOG_METHODS),
            horizontal=True,
            help="log(x) exige des valeurs strictement positives ; log(1 + x) accepte les valeurs nulles.",
            key="log_method",
        )
        if log_cols:
            rows = []
            for col in log_cols:
                info = cl.diagnose_transformation(df[col])
                rows.append({
                    "Variable": col,
                    "Minimum": info["minimum"],
                    "Asymétrie": None if info["asymetrie"] is None else round(info["asymetrie"], 3),
                    "log(x) applicable": info["log_possible"],
                    "log(1 + x) applicable": info["log1p_possible"],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Une forte asymétrie positive indique souvent qu'une transformation logarithmique symétrise la distribution.")
        run_step("log", lambda d: cl.log_transform(d, log_cols, log_method))
    else:
        st.info("Aucune variable numérique disponible.")

    st.subheader("Transformation de Box-Cox")
    if numeric:
        bc_col = st.selectbox("Variable numérique", numeric, key="bc_col")
        info = cl.diagnose_transformation(df[bc_col])
        st.write(
            f"Valeur minimale : **{info['minimum']}** · Observations valides : **{info['observations']}** · "
            f"Box-Cox applicable : **{'oui' if info['boxcox_possible'] else 'non'}**"
        )
        run_step("boxcox", lambda d: cl.boxcox_transform(d, bc_col))
    else:
        st.info("Aucune variable numérique disponible.")

with tab_hist:
    st.subheader("Historique des transformations")
    history = get_history()
    if not history:
        st.info("Aucune transformation appliquée.")
    else:
        for i, step in enumerate(history, 1):
            st.write(f"{i}. {step}")

    st.subheader("Comparaison avec les données originales")
    original = get_original_df()
    st.dataframe(cl.summary_comparison(original, df), hide_index=True)
    with st.expander("Détail par variable"):
        st.dataframe(cl.column_changes(original, df), hide_index=True)