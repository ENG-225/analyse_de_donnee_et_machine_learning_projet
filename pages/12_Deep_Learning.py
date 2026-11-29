"""Deep Learning : conception interactive d'un réseau Keras, entraînement, évaluation et réutilisation."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report

from modules import dl_charts as dc
from modules import deep_learning as dl
from modules import modeling_charts as mc
from modules import ml_charts as mlc
from modules.logistic_model import pr_summary, roc_summary, threshold_grid, threshold_metrics
from modules.loader import load_dataset
from modules.modeling_common import ModelingError
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info
from utils.validation import DataLoadError

STATE_KEY = "dl_output"
PROBLEM_LABELS = {
    dl.PROBLEM_REG: "Régression",
    dl.PROBLEM_BIN: "Classification binaire",
    dl.PROBLEM_MULTI: "Classification multiclasse",
}


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


load_css()
sidebar_info()
require_dataset()

st.title("🧠 Deep Learning avec TensorFlow / Keras")
st.caption(
    "Conçoit, entraîne et évalue un réseau de neurones. Les données de test ne servent ni à l'entraînement, "
    "ni à l'arrêt anticipé, ni au choix des hyperparamètres."
)

if not dl.tensorflow_available():
    st.error(
        "TensorFlow n'est pas installé. Dans le terminal, exécutez : "
        "`.venv\\Scripts\\python.exe -m pip install \"tensorflow>=2.16\"`."
    )
    st.stop()

df = get_working_df()
types, _ = cached_profile(df)
all_cols = list(df.columns)

# 1. Définition du problème
st.subheader("1. Définition du problème")
target = st.selectbox("Variable cible", all_cols, key="dl_target")
problem = st.radio(
    "Type de problème",
    list(PROBLEM_LABELS),
    format_func=lambda k: PROBLEM_LABELS[k],
    horizontal=True,
    key="dl_problem",
)
numeric_cols = [c for c in all_cols if types[c] == NUMERIC and c != target]
cat_cols = [c for c in all_cols if types[c] in (CATEGORICAL, BOOLEAN) and c != target]
num_sel = st.multiselect("Variables explicatives numériques", numeric_cols, default=numeric_cols, key="dl_num")
cat_sel = st.multiselect("Variables explicatives catégorielles", cat_cols, key="dl_cat")

c1, c2, c3 = st.columns(3)
test_size = c1.slider("Proportion de test", 0.1, 0.3, 0.2, 0.05, key="dl_test")
val_size = c2.slider("Proportion de validation", 0.1, 0.3, 0.2, 0.05, key="dl_val")
seed = int(c3.number_input("Graine aléatoire", value=42, step=1, key="dl_seed"))

c4, c5, c6 = st.columns(3)
epochs = c4.slider("Nombre maximal d'époques", 5, 300, 100, 5, key="dl_epochs")
batch_size = c5.select_slider("Taille des lots (batch_size)", [16, 32, 64, 128, 256], 32, key="dl_batch")
scale_method = c6.radio(
    "Mise à l'échelle des variables numériques",
    ["standard", "minmax"],
    format_func=lambda k: "Standardisation (z-score)" if k == "standard" else "Normalisation min-max",
    key="dl_scale",
)

# 2. Architecture
st.subheader("2. Architecture et optimisation")
n_layers = st.slider("Nombre de couches cachées", 1, dl.MAX_HIDDEN_LAYERS, 2, key="dl_nlayers")
hidden = []
for i in range(n_layers):
    with st.expander(f"Couche cachée {i + 1}", expanded=i == 0):
        a, b, c, d = st.columns(4)
        units = a.slider("Neurones", 4, 256, 64 if i == 0 else 32, 4, key=f"dl_u{i}")
        activation = b.selectbox("Activation", dl.ACTIVATIONS, key=f"dl_a{i}")
        dropout = c.slider("Dropout", 0.0, dl.MAX_DROPOUT, 0.0 if i == 0 else 0.2, 0.05, key=f"dl_d{i}")
        batchnorm = d.checkbox("BatchNormalization", value=False, key=f"dl_bn{i}")
        hidden.append({"units": units, "activation": activation, "dropout": dropout, "batchnorm": batchnorm})

c1, c2, c3 = st.columns(3)
optimizer_name = c1.selectbox("Optimiseur", dl.OPTIMIZERS, key="dl_opt")
learning_rate = c2.select_slider(
    "Taux d'apprentissage", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 1e-3,
    format_func=lambda v: f"{v:g}", key="dl_lr",
)
regression_loss = c3.selectbox(
    "Fonction de perte (régression)", dl.REGRESSION_LOSSES,
    disabled=problem != dl.PROBLEM_REG, key="dl_loss",
)

c4, c5, c6 = st.columns(3)
l1 = c4.number_input("Régularisation L1", 0.0, 0.1, 0.0, 0.0001, format="%.4f", key="dl_l1")
l2 = c5.number_input("Régularisation L2", 0.0, 0.1, 0.0, 0.0001, format="%.4f", key="dl_l2")
patience = c6.slider("Patience (arrêt anticipé)", 2, 30, 10, key="dl_pat")

c7, c8 = st.columns(2)
lr_patience = c7.slider("Patience de réduction du taux d'apprentissage", 1, 10, 4, key="dl_lrpat")
balance = c8.checkbox(
    "Pondérer les classes (données déséquilibrées)",
    value=True, disabled=problem == dl.PROBLEM_REG, key="dl_balance",
)
st.caption(
    "La couche de sortie est adaptée automatiquement : une unité et une sigmoïde pour la classification binaire, "
    "une unité linéaire pour la régression, et une couche softmax à K unités pour la multiclasse."
)

# 3. Entraînement
st.subheader("3. Entraînement")
if st.button("Entraîner le réseau de neurones", type="primary", key="dl_run"):
    if not (num_sel or cat_sel):
        st.error("Choisissez au moins une variable explicative.")
    else:
        bar = st.progress(0.0, text="Préparation des données…")
        live = st.empty()

        def progress(epoch, total, logs):
            bar.progress(min(epoch / total, 1.0), text=f"Époque {epoch}/{total}")
            live.write({k: round(v, 4) for k, v in logs.items() if isinstance(v, (int, float))})

        try:
            st.session_state[STATE_KEY] = dl.run_experiment(
                df, target, num_sel, cat_sel, problem,
                test_size=test_size, val_size=val_size, seed=seed, epochs=epochs,
                batch_size=batch_size, patience=patience, lr_patience=lr_patience,
                scale_method=scale_method, hidden=hidden, optimizer_name=optimizer_name,
                learning_rate=learning_rate, regression_loss=regression_loss,
                l1=l1, l2=l2, balance=balance, progress=progress,
            )   
            bar.progress(1.0, text="Entraînement terminé")
        except ModelingError as exc:
            st.session_state[STATE_KEY] = None
            bar.empty()
            st.error(str(exc))

out = st.session_state.get(STATE_KEY)
if not out:
    st.info("Configurez le réseau puis lancez l'entraînement.")
    st.stop()

# 4. Architecture et données
st.subheader("4. Architecture du réseau et données")
summary = out["summary"]
input_shape = summary["input_shape"]     # ex. (None, 5) : la première dimension est la taille du lot
output_shape = summary["output_shape"]   # ex. (None, 1)
n_inputs = input_shape[-1]               # nombre de variables après prétraitement
n_outputs = output_shape[-1]             # nombre de sorties (1, 1 par classe, ou K pour la multiclasse)

st.code(summary["text"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Paramètres entraînables", fmt_int(summary["trainable"]))
c2.metric("Paramètres non entraînables", fmt_int(summary["non_trainable"]))
c3.metric("Variables d'entrée", fmt_int(n_inputs))
c4.metric("Sorties", fmt_int(n_outputs))
st.caption(f"Formes du réseau : entrée {input_shape}, sortie {output_shape} (la première dimension est la taille du lot).")

st.write(
    f"Entraînement : **{out['n_train']}** · validation : **{out['n_val']}** · test : **{out['n_test']}**"
)
if out["removed"]:
    st.caption(f"{out['removed']} observation(s) exclue(s) car la cible est manquante.")
if out["dropped"]:
    st.warning(f"Variables constantes écartées : {', '.join(out['dropped'])}.")

# 5. Apprentissage
st.subheader("5. Apprentissage")
info = out["train_info"]
history = out["history"]
st.write(
    f"Époques exécutées : **{info['epochs_run']}** / {out['epochs_max']} · meilleure époque : "
    f"**{info['best_epoch']}** · durée : **{info['duration']:.1f} s**"
)
for message in dl.diagnose_fit(history, info["epochs_run"], out["epochs_max"]):
    st.info(message)

metric_keys = [k for k in history if not k.startswith("val_") and k not in ("loss", "lr", "learning_rate")]
c1, c2 = st.columns(2)
c1.plotly_chart(dc.learning_curve_figure(history, "loss", "Perte (entraînement et validation)"), key="dl_loss_plot")
if metric_keys:
    chosen_metric = c2.selectbox("Métrique affichée", metric_keys, key="dl_metric_choice")
    c2.plotly_chart(
        dc.learning_curve_figure(history, chosen_metric, f"Métrique : {chosen_metric}"),
        key="dl_metric_plot",
    )
st.plotly_chart(dc.gap_figure(history), key="dl_gap_plot")
st.caption(
    "Surapprentissage : la validation se dégrade pendant que l'entraînement continue de s'améliorer. "
    "Sous-apprentissage : les deux courbes restent élevées et proches."
)

# 6. Évaluation
st.subheader("6. Évaluation sur le jeu de test")
ev = out["evaluation"]
st.dataframe(pd.DataFrame([ev["metrics"]]).round(4), hide_index=True)
st.write("Référence (prédicteur naïf) : " + " · ".join(f"{k} = {v:.4f}" for k, v in out["baseline"].items()))
if out["problem"] != dl.PROBLEM_REG:
    main_value = ev["metrics"].get("Accuracy")
    if main_value is not None and out["baseline"]:
        base_value = list(out["baseline"].values())[0]
        if main_value <= base_value:
            st.warning(
                "Le réseau ne fait pas mieux qu'un prédicteur naïf : il n'apprend pas assez, "
                "ou les données sont peu informatives."
            )

y_test = out["y_test"]
if out["problem"] == dl.PROBLEM_REG:
    pred = ev["pred"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(mc.actual_vs_predicted_figure(y_test, pred), key="dl_avp")
    c2.plotly_chart(mc.residuals_vs_fitted_figure(pred, y_test - pred), key="dl_res")
    st.caption("Les résidus doivent être répartis au hasard autour de zéro, sans forme particulière.")
else:
    labels = out["classes"]
    st.plotly_chart(mlc.confusion_matrix_figure(y_test, ev["pred"], labels), key="dl_cm")
    st.code(classification_report(y_test, ev["pred"], target_names=labels, zero_division=0))

    if out["problem"] == dl.PROBLEM_BIN:
        threshold = st.slider("Seuil de classification", 0.05, 0.95, 0.5, 0.01, key="dl_threshold")
        p1 = ev["p1"]
        live = threshold_metrics(y_test, p1, threshold)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Précision", f"{live['Précision']:.3f}")
        c2.metric("Rappel", f"{live['Rappel']:.3f}")
        c3.metric("Spécificité", f"{live['Spécificité']:.3f}")
        c4.metric("F1", f"{live['F1']:.3f}")
        c5.metric("Faux positifs / négatifs", f"{live['FP']} / {live['FN']}")
        grid = threshold_grid(y_test, p1)
        st.plotly_chart(mc.threshold_rates_figure(grid, threshold), key="dl_thr_rates")
        st.plotly_chart(mc.threshold_errors_figure(grid, threshold), key="dl_thr_errors")
        roc = roc_summary(y_test, p1)
        pr = pr_summary(y_test, p1)
        c1, c2 = st.columns(2)
        c1.plotly_chart(mc.roc_figure(roc["fpr"], roc["tpr"], roc["auc"]), key="dl_roc")
        c2.plotly_chart(mc.pr_figure(pr["recall"], pr["precision"], pr["ap"], pr["baseline"]), key="dl_pr")
        st.caption("Le seuil ne réentraîne pas le réseau : il modifie seulement la règle de décision sur les probabilités.")

# 7. Comparaison
st.subheader("7. Comparaison avec le Machine Learning")
st.dataframe(out["comparison"].round(4), hide_index=True)
st.caption(
    "Tous les modèles sont évalués sur les mêmes observations de test. Les modèles classiques sont entraînés "
    "sur l'entraînement seul, avec leurs paramètres par défaut. Les réseaux de neurones ne surpassent pas "
    "systématiquement les algorithmes classiques, surtout sur des données tabulaires de petite ou moyenne taille."
)

# 8. Sauvegarde et réutilisation
st.subheader("8. Sauvegarde et réutilisation")
if st.button("Sauvegarder ce réseau", key="dl_save"):
    folder = dl.save_bundle(out["model"], out["prep"], out["meta"])
    st.success(f"Modèle sauvegardé dans : {folder}")

bundles = dl.list_bundles()
if not bundles:
    st.info("Aucun modèle sauvegardé pour le moment.")
else:
    chosen = st.selectbox("Modèle sauvegardé", bundles, format_func=lambda p: p.name, key="dl_bundle")
    new_file = st.file_uploader(
        "Nouvelles données à prédire (même structure que l'entraînement)",
        type=["csv", "xlsx", "xls", "json", "parquet", "sas7bdat"],
        key="dl_new_file",
    )
    if st.button("Générer les prédictions", key="dl_predict") and new_file is not None:
        try:
            new_df = load_dataset(new_file.getvalue(), new_file.name)
            model, prep, _ = dl.load_bundle(chosen)
            X_new, unseen = dl.validate_new_data(prep, new_df)
            predictions = dl.predict_new(model, prep, X_new)
            st.dataframe(predictions.head(500))
            if unseen:
                st.warning(
                    "Modalités absentes de l'entraînement (traitées comme la modalité de référence) : "
                    + ", ".join(f"« {k} » ({v})" for k, v in unseen.items())
                )
        except (ModelingError, DataLoadError) as exc:
            st.error(str(exc))
    st.caption(
        "Chargez uniquement des modèles créés par cette application : un fichier de modèle peut contenir du code "
        "exécutable et doit provenir d'une source de confiance."
    )