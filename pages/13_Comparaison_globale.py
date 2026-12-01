"""Comparaison globale : statistiques, Machine Learning et Deep Learning, puis sélection du meilleur modèle."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import roc_curve

from modules import deep_learning as dl
from modules import dl_charts as dc
from modules import global_comparison as gcmp
from modules import modeling_charts as mc
from modules import ml_charts as mlc
from modules.modeling_common import ModelingError
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.errors import report
from utils.state import get_working_df
from utils.ui import load_css, page_header, require_dataset, sidebar_info

STATE_KEY = "gcmp_output"
PROBLEM_LABELS = {
    dl.PROBLEM_REG: "Régression",
    dl.PROBLEM_BIN: "Classification binaire",
    dl.PROBLEM_MULTI: "Classification multiclasse",
}


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


load_css()
sidebar_info()
require_dataset()

page_header(
    "🏆",
    "Comparaison globale",
    "Compare des modèles statistiques, de Machine Learning et de Deep Learning sur un protocole unique, "
    "puis sélectionne le meilleur modèle sur la validation.",
)

df = get_working_df()
types, _ = cached_profile(df)
all_cols = list(df.columns)

# 1. Problème et variables
st.subheader("1. Problème et variables")
target = st.selectbox("Variable cible", all_cols, key="gcmp_target")
problem = st.radio(
    "Type de problème",
    list(PROBLEM_LABELS),
    format_func=lambda k: PROBLEM_LABELS[k],
    horizontal=True,
    key="gcmp_problem",
)
numeric_cols = [c for c in all_cols if types[c] == NUMERIC and c != target]
cat_cols = [c for c in all_cols if types[c] in (CATEGORICAL, BOOLEAN) and c != target]
numeric_sel = st.multiselect("Variables explicatives numériques", numeric_cols, default=numeric_cols, key="gcmp_num")
cat_sel = st.multiselect("Variables explicatives catégorielles", cat_cols, key="gcmp_cat")

# 2. Protocole
st.subheader("2. Protocole d'évaluation")
c1, c2, c3, c4 = st.columns(4)
test_size = c1.slider("Proportion de test", 0.1, 0.3, 0.2, 0.05, key="gcmp_test")
val_size = c2.slider("Proportion de validation", 0.1, 0.3, 0.2, 0.05, key="gcmp_val")
seed = int(c3.number_input("Graine aléatoire", value=42, step=1, key="gcmp_seed"))
stratify = c4.checkbox(
    "Stratifier", value=problem != dl.PROBLEM_REG,
    disabled=problem == dl.PROBLEM_REG, key="gcmp_strat",
)

# 3. Métrique et modèles
st.subheader("3. Métrique de sélection et modèles")
metric = st.selectbox(
    "Métrique de sélection (calculée sur la validation)",
    list(gcmp.METRICS[problem]),
    key="gcmp_metric",
)
available = list(gcmp.MODELS_BY_PROBLEM[problem])
if not dl.tensorflow_available():
    available = [m for m in available if m != "dl"]
    st.info("TensorFlow n'est pas installé : le réseau de neurones est exclu de la comparaison.")
models = st.multiselect(
    "Modèles à comparer",
    available,
    default=available,
    format_func=lambda k: f"{gcmp.LABEL_OF[k]} · {gcmp.FAMILY_OF[k]}",
    key="gcmp_models",
)

with st.expander("Paramètres du réseau de neurones (utilisés seulement si Keras est sélectionné)"):
    n_layers = st.slider("Nombre de couches cachées", 1, dl.MAX_HIDDEN_LAYERS, 2, key="gcmp_nlayers")
    hidden = []
    for i in range(n_layers):
        a, b, c = st.columns(3)
        units = a.slider(f"Neurones couche {i + 1}", 4, 256, 32, 4, key=f"gcmp_u{i}")
        activation = b.selectbox(f"Activation couche {i + 1}", dl.ACTIVATIONS, key=f"gcmp_a{i}")
        dropout = c.slider(f"Dropout couche {i + 1}", 0.0, dl.MAX_DROPOUT, 0.1 if i else 0.0, 0.05, key=f"gcmp_d{i}")
        hidden.append({"units": units, "activation": activation, "dropout": dropout, "batchnorm": False})
    d1, d2, d3, d4 = st.columns(4)
    dl_epochs = d1.slider("Époques maximum", 5, 200, 50, 5, key="gcmp_epochs")
    dl_batch = d2.select_slider("Taille des lots", [16, 32, 64, 128], 32, key="gcmp_batch")
    dl_patience = d3.slider("Patience (arrêt anticipé)", 2, 30, 8, key="gcmp_pat")
    dl_optimizer = d4.selectbox("Optimiseur", dl.OPTIMIZERS, key="gcmp_opt")
    e1, e2, e3, e4 = st.columns(4)
    dl_lr = e1.select_slider(
        "Taux d'apprentissage", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 1e-3,
        format_func=lambda v: f"{v:g}", key="gcmp_lr",
    )
    dl_lr_patience = e2.slider("Patience de réduction du taux", 1, 10, 3, key="gcmp_lrpat")
    dl_scale = e3.radio("Mise à l'échelle", ["standard", "minmax"], key="gcmp_scale")
    dl_balance = e4.checkbox("Pondérer les classes", value=True, key="gcmp_balance")
    f1, f2, f3 = st.columns(3)
    dl_loss = f1.selectbox(
        "Perte (régression)", dl.REGRESSION_LOSSES, key="gcmp_loss",
        disabled=problem != dl.PROBLEM_REG,
    )
    dl_l1 = f2.number_input("L1", 0.0, 0.1, 0.0, 0.0001, format="%.4f", key="gcmp_l1")
    dl_l2 = f3.number_input("L2", 0.0, 0.1, 0.0, 0.0001, format="%.4f", key="gcmp_l2")

cfg = {
    "target": target,
    "problem": problem,
    "numeric": numeric_sel,
    "categorical": cat_sel,
    "models": models,
    "metric": metric,
    "test_size": test_size,
    "val_size": val_size,
    "seed": seed,
    "stratify": bool(stratify),
    "dl_epochs": dl_epochs,
    "dl_batch": dl_batch,
    "dl_patience": dl_patience,
    "dl_lr_patience": dl_lr_patience,
    "dl_hidden": hidden,
    "dl_optimizer": dl_optimizer,
    "dl_lr": dl_lr,
    "dl_loss": dl_loss,
    "dl_scale": dl_scale,
    "dl_balance": dl_balance,
    "dl_l1": dl_l1,
    "dl_l2": dl_l2,
}
signature = gcmp.config_signature(cfg)

# 4. Calcul contrôlé
st.subheader("4. Lancer le calcul")
st.caption("Le calcul ne se relance que lorsque vous cliquez. Les résultats restent affichés jusqu'au prochain calcul.")
if st.button("Lancer la comparaison", type="primary", key="gcmp_run"):
    if not models:
        st.error("Sélectionnez au moins un modèle.")
    elif not (numeric_sel or cat_sel):
        st.error("Choisissez au moins une variable explicative.")
    else:
        bar = st.progress(0.0, text="Préparation du protocole…")
        live = st.empty()

        def progress(epoch, total, logs):
            bar.progress(min(epoch / total, 1.0), text=f"Réseau de neurones : époque {epoch}/{total}")
            live.write({k: round(v, 4) for k, v in logs.items() if isinstance(v, (int, float))})

        try:
            st.session_state[STATE_KEY] = gcmp.run_comparison(df, cfg, progress=progress)
            bar.progress(1.0, text="Comparaison terminée")
        except ModelingError as exc:
            st.session_state[STATE_KEY] = None
            bar.empty()
            report(exc, "comparaison globale")
        except Exception as exc:
            st.session_state[STATE_KEY] = None
            bar.empty()
            report(exc, "comparaison globale")

state = st.session_state.get(STATE_KEY)
if not state:
    st.info("Configurez le protocole puis lancez la comparaison.")
    st.stop()

if state["signature"] != signature:
    st.warning(
        "La configuration a changé depuis le dernier calcul : les résultats affichés ne correspondent plus "
        "aux paramètres actuels. Relancez la comparaison pour les mettre à jour."
    )

proto = state["protocol"]
results = state["results"]
ok_results = [r for r in results if r["status"] == "ok"]
metric_name = state["metric"]
greater = gcmp.METRICS[state["problem"]][metric_name]
direction = "plus grand est meilleur" if greater else "plus petit est meilleur"

# 5. Protocole et avertissements
st.subheader("5. Protocole et avertissements")
c1, c2, c3 = st.columns(3)
c1.metric("Entraînement", len(proto["splits"]["train"][1]))
c2.metric("Validation", len(proto["splits"]["val"][1]))
c3.metric("Test", len(proto["splits"]["test"][1]))
for warning in proto["warnings"]:
    st.warning(warning)
for note in state["notes"]:
    st.info(note)

# 6. Tableau comparatif
st.subheader("6. Tableau comparatif")
table = state["table"]
st.caption(f"Métrique de sélection : **{metric_name}** ({direction}). Le tri suit la validation.")
st.dataframe(table.round(4), hide_index=True, use_container_width=True)

best = state["best"]
if best is None:
    st.error("Aucun modèle n'a abouti : consultez les messages d'erreur du tableau.")
else:
    st.success(
        f"Meilleur modèle selon la validation : **{best['label']}** · {metric_name} validation = "
        f"{fmt(best['main_values']['val'])} · {metric_name} test (vérification finale) = "
        f"{fmt(best['main_values']['test'])}."
    )
    test_value = best["main_values"]["test"]
    val_value = best["main_values"]["val"]
    if test_value is not None and val_value is not None:
        gap = test_value - val_value
        if abs(gap) > 0.1 * max(abs(val_value), 1e-9):
            st.warning(
                "Écart notable entre validation et test pour le modèle retenu : la sélection peut être optimiste. "
                "Vérifiez la stabilité avec une autre graine ou un autre découpage."
            )

# 7. Graphiques comparatifs
st.subheader("7. Graphiques comparatifs")
if ok_results:
    rows = []
    for r in ok_results:
        for split, label in gcmp.SPLIT_LABELS.items():
            rows.append({"Modèle": r["label"], "Découpage": label, "Valeur": r["main_values"][split]})
    chart_df = pd.DataFrame(rows).dropna()
    fig = px.bar(
        chart_df, x="Modèle", y="Valeur", color="Découpage", barmode="group",
        title=f"{metric_name} par découpage (entraînement, validation, test)",
    )
    st.plotly_chart(fig, key="gcmp_bar")

    times = pd.DataFrame([{"Modèle": r["label"], "Durée (s)": r["duration"]} for r in ok_results])
    st.plotly_chart(px.bar(times, x="Modèle", y="Durée (s)", title="Durée d'entraînement"), key="gcmp_time")
    st.caption(
        "Un écart important entre entraînement et validation signale un surapprentissage. "
        "Un coût de calcul élevé doit être mis en regard du gain de performance."
    )
else:
    st.info("Aucun modèle n'a abouti : aucun graphique à afficher.")

# 8. Détail par modèle
st.subheader("8. Résultats détaillés par modèle")
if ok_results:
    tabs = st.tabs([r["label"] for r in ok_results])
    for tab, r in zip(tabs, ok_results):
        with tab:
            st.markdown(f"**Famille :** {r['family']}")
            st.markdown("**Métriques par découpage**")
            st.dataframe(pd.DataFrame(r["metrics"]).T.round(4), use_container_width=True)
            st.markdown("**Paramètres utilisés**")
            st.json(r["params"])

            y_test = r["y"]["test"]
            pred_test = r["pred"]["test"]
            c1, c2 = st.columns(2)
            if state["problem"] == dl.PROBLEM_REG:
                c1.plotly_chart(mc.actual_vs_predicted_figure(y_test, pred_test), key=f"gcmp_avp_{r['name']}")
                c2.plotly_chart(
                    mc.residuals_vs_fitted_figure(pred_test, y_test - pred_test),
                    key=f"gcmp_res_{r['name']}",
                )
            else:
                c1.plotly_chart(
                    mlc.confusion_matrix_figure(y_test, pred_test, proto["classes"]),
                    key=f"gcmp_cm_{r['name']}",
                )
                if state["problem"] == dl.PROBLEM_BIN and r["proba"] is not None:
                    fpr, tpr, _ = roc_curve(y_test, r["proba"]["test"][:, 1])
                    c2.plotly_chart(
                        mc.roc_figure(fpr, tpr, r["metrics"]["test"]["ROC-AUC"]),
                        key=f"gcmp_roc_{r['name']}",
                    )
            if r.get("history"):
                st.plotly_chart(
                    dc.learning_curve_figure(r["history"], "loss", "Perte pendant l'entraînement"),
                    key=f"gcmp_hist_{r['name']}",
                )

# 9. Exports
st.subheader("9. Exports")
c1, c2 = st.columns(2)
c1.download_button(
    "Télécharger le tableau (CSV)",
    data=gcmp.export_csv(table),
    file_name="comparaison_globale.csv",
    mime="text/csv",
    key="gcmp_csv",
)
c2.download_button(
    "Télécharger le classeur (Excel)",
    data=gcmp.export_excel(table, results, proto["warnings"] + state["notes"]),
    file_name="comparaison_globale.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    key="gcmp_xlsx",
)

# 10. Sauvegarde du modèle retenu
st.subheader("10. Sauvegarde du modèle retenu")
if not ok_results:
    st.info("Aucun modèle à sauvegarder.")
else:
    names = [r["name"] for r in ok_results]
    default_index = names.index(best["name"]) if best is not None else 0
    chosen_name = st.selectbox(
        "Modèle à sauvegarder",
        names,
        index=default_index,
        format_func=lambda n: gcmp.LABEL_OF[n],
        key="gcmp_save_choice",
    )
    st.caption("Par défaut, le modèle retenu est celui qui a la meilleure validation. Vous pouvez en choisir un autre.")
    if st.button("Sauvegarder ce modèle", key="gcmp_save"):
        chosen = next(r for r in results if r["name"] == chosen_name)
        try:
            folder = gcmp.save_model(chosen, state["cfg"], proto)
            st.success(f"Modèle sauvegardé dans : {folder}")
        except Exception as exc:
            report(exc, "sauvegarde du modèle")
    st.caption(
        "Les modèles statistiques et le Deep Learning sont sauvegardés sans pickle. Les pipelines scikit-learn "
        "utilisent joblib : chargez uniquement des fichiers que vous avez générés."
    )