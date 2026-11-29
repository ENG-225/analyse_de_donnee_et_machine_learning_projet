"""Régression logistique binaire : inférence (statsmodels), prédiction et évaluation (scikit-learn).

- Inférence : statsmodels sur les données d'entraînement, uniquement sans régularisation.
- Prédiction : pipeline scikit-learn (imputation, standardisation, encodage, L1/L2 optionnelle).
- Évaluation : sur le jeu de test si un découpage est demandé, sinon sur l'entraînement (optimiste).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from modules.modeling_common import (
    MIN_ROWS,
    SEED,
    ModelingError,
    build_preprocessor,
    fit_encoder,
    split_frame,
    transform_encoder,
)

PENALTIES = ("aucune", "l2", "l1")
DEFAULT_THRESHOLD = 0.5
CALIBRATION_BINS = 10
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def prepare_binary(df: pd.DataFrame, target: str, numeric, categorical, positive: str):
    features = list(numeric) + list(categorical)
    if target in features:
        raise ModelingError("La variable cible ne peut pas être aussi une variable explicative.")
    if not features:
        raise ModelingError("Choisissez au moins une variable explicative.")

    labels = df[target]
    levels = sorted(labels.dropna().astype(str).unique())
    if len(levels) != 2:
        raise ModelingError(f"La variable cible doit avoir exactement deux modalités : elle en a {len(levels)}.")
    if positive not in levels:
        raise ModelingError("La catégorie positive choisie n'existe pas dans la variable cible.")

    mask = labels.notna()
    X = df.loc[mask, features].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    y = (labels[mask].astype(str) == positive).astype(int)
    if len(y) < MIN_ROWS:
        raise ModelingError(f"Au moins {MIN_ROWS} observations sont nécessaires (il en reste {len(y)}).")
    return X, y, int(len(df) - mask.sum())


def fit_pipeline(X_train, y_train, numeric, categorical, penalty: str, C: float):
    """Pipeline complet entraîné sur l'entraînement uniquement : aucune statistique du test n'est utilisée."""
    prep = build_preprocessor(numeric, categorical, scale=True)
    if penalty == "aucune":
        clf = LogisticRegression(penalty=None, max_iter=5000)
    elif penalty == "l2":
        clf = LogisticRegression(penalty="l2", C=C, max_iter=5000)
    else:
        clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_train, y_train)
    return pipe


def fit_inference_model(X_train, y_train, numeric, categorical):
    """Modèle statsmodels non régularisé pour les coefficients, erreurs standards et p-values."""
    enc = fit_encoder(X_train, numeric, categorical)
    design = sm.add_constant(transform_encoder(enc, X_train), has_constant="add")
    if design.shape[1] >= len(y_train) - 1:
        raise ModelingError("Il y a trop de variables explicatives pour le nombre d'observations.")
    try:
        model = sm.Logit(y_train.to_numpy(dtype=float), design).fit(disp=0, maxiter=200)
    except Exception as exc:
        raise ModelingError(
            "Le modèle d'inférence ne converge pas (séparation parfaite ou colinéarité). "
            "Retirez une variable explicative ou appliquez une régularisation."
        ) from exc
    if not model.mle_retvals.get("converged", True):
        raise ModelingError(
            "Le modèle d'inférence n'a pas convergé. Retirez une variable explicative ou appliquez une régularisation."
        )
    return model


def logit_coefficients(model) -> pd.DataFrame:
    conf = model.conf_int()
    return pd.DataFrame({
        "Coefficient": model.params,
        "Erreur standard": model.bse,
        "z": model.tvalues,
        "p-value": model.pvalues,
        "IC 95 % inf.": conf[0],
        "IC 95 % sup.": conf[1],
    })


def odds_ratios(model) -> pd.DataFrame:
    conf = model.conf_int()
    return pd.DataFrame({
        "Odds ratio": np.exp(model.params),
        "IC 95 % inf.": np.exp(conf[0]),
        "IC 95 % sup.": np.exp(conf[1]),
    })


def logit_summary(model) -> dict:
    return {
        "Log-vraisemblance": float(model.llf),
        "Statistique LR (significativité globale)": float(model.llr),
        "p-value globale (test LR)": float(model.llr_pvalue),
        "Pseudo R² de McFadden": float(model.prsquared),
        "AIC": float(model.aic),
        "Observations (entraînement)": int(model.nobs),
    }


def regularized_coefficients(pipe) -> pd.DataFrame:
    """Coefficients d'un modèle régularisé, sur l'échelle standardisée. Aucune p-value n'est fournie."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    return pd.DataFrame({
        "Variable (transformée)": names,
        "Coefficient (échelle standardisée)": coefs,
    })


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    y = np.asarray(y_true).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Seuil": float(threshold),
        "VP": int(tp),
        "FP": int(fp),
        "VN": int(tn),
        "FN": int(fn),
        "Exactitude": float(accuracy_score(y, pred)),
        "Précision": float(precision_score(y, pred, zero_division=0)),
        "Rappel": float(recall_score(y, pred, zero_division=0)),
        "Spécificité": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
        "F1": float(f1_score(y, pred, zero_division=0)),
    }


def threshold_grid(y_true, proba) -> pd.DataFrame:
    return pd.DataFrame([threshold_metrics(y_true, proba, t) for t in THRESHOLD_GRID])


def classification_report_table(y_true, proba, threshold: float) -> pd.DataFrame:
    pred = (np.asarray(proba) >= threshold).astype(int)
    report = classification_report(
        np.asarray(y_true).astype(int), pred, labels=[0, 1],
        target_names=["Négatif (0)", "Positif (1)"], output_dict=True, zero_division=0,
    )
    rows = []
    for name, values in report.items():
        if isinstance(values, dict):
            rows.append({"Classe": name, **{k: round(float(v), 4) for k, v in values.items()}})
    return pd.DataFrame(rows).set_index("Classe")


def roc_summary(y_true, proba) -> dict:
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) < 2:
        raise ModelingError("La courbe ROC exige des observations des deux classes.")
    fpr, tpr, thresholds = roc_curve(y, proba)
    auc = float(roc_auc_score(y, proba))
    youden = tpr - fpr
    best = int(np.argmax(youden))
    best_threshold = float(thresholds[best]) if np.isfinite(thresholds[best]) else DEFAULT_THRESHOLD
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc,
        "youden_threshold": min(max(best_threshold, 0.0), 1.0),
        "youden_index": float(youden[best]),
    }


def pr_summary(y_true, proba) -> dict:
    y = np.asarray(y_true).astype(int)
    precision, recall, _ = precision_recall_curve(y, proba)
    return {
        "precision": precision,
        "recall": recall,
        "ap": float(average_precision_score(y, proba)),
        "baseline": float(y.mean()),
    }


def calibration_summary(y_true, proba) -> dict | None:
    try:
        prob_true, prob_pred = calibration_curve(
            np.asarray(y_true).astype(int), proba, n_bins=CALIBRATION_BINS, strategy="uniform",
        )
    except ValueError:
        return None
    return {
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "brier": float(brier_score_loss(np.asarray(y_true).astype(int), proba)),
    }


def run_logistic(df: pd.DataFrame, target: str, positive: str, numeric, categorical,
                 test_size: float, stratify: bool, penalty: str, C: float,
                 threshold: float, seed: int = SEED) -> dict:
    if penalty not in PENALTIES:
        raise ModelingError(f"Régularisation inconnue : {penalty}.")
    if not 0 < threshold < 1:
        raise ModelingError("Le seuil de classification doit être strictement compris entre 0 et 1.")

    X, y, removed = prepare_binary(df, target, numeric, categorical, positive)
    X_tr, X_te, y_tr, y_te = split_frame(X, y, test_size, seed, stratify)
    if y_tr.nunique() < 2:
        raise ModelingError("L'ensemble d'entraînement ne contient qu'une seule classe de la cible.")

    pipe = fit_pipeline(X_tr, y_tr, numeric, categorical, penalty, C)
    proba_all = pd.Series(pipe.predict_proba(X)[:, 1], index=X.index)

    if X_te is not None:
        y_eval, proba_eval, eval_label = y_te, proba_all.loc[y_te.index], "test"
    else:
        y_eval, proba_eval, eval_label = y_tr, proba_all.loc[y_tr.index], "entraînement (aucun découpage)"
    if y_eval.nunique() < 2:
        raise ModelingError("L'ensemble d'évaluation ne contient qu'une seule classe : augmentez la taille du test.")

    y_e = y_eval.to_numpy().astype(int)
    p_e = proba_eval.to_numpy()
    roc = roc_summary(y_e, p_e)
    auc_train = float(roc_auc_score(y_tr, proba_all.loc[y_tr.index])) if y_tr.nunique() > 1 else float("nan")

    subset = pd.Series("entraînement", index=X.index)
    if X_te is not None:
        subset.loc[X_te.index] = "test"

    inference = None
    if penalty == "aucune":
        model = fit_inference_model(X_tr, y_tr, numeric, categorical)
        inference = {
            "coef": logit_coefficients(model),
            "odds": odds_ratios(model),
            "summary": logit_summary(model),
        }

    predictions = pd.DataFrame({
        "Ensemble": subset,
        "Probabilité prédite": proba_all.round(4),
        "Classe prédite": np.where(proba_all >= threshold, positive, "autre"),
        "Classe réelle": np.where(y == 1, positive, "autre"),
    }, index=X.index)

    return {
        "removed": removed,
        "n_train": len(y_tr),
        "n_test": 0 if y_te is None else len(y_te),
        "eval_label": eval_label,
        "positive_share": float(y.mean()),
        "pipe": pipe,
        "inference": inference,
        "regularized_coef": None if penalty == "aucune" else regularized_coefficients(pipe),
        "metrics": threshold_metrics(y_e, p_e, threshold),
        "report": classification_report_table(y_e, p_e, threshold),
        "roc": roc,
        "auc_train": auc_train,
        "pr": pr_summary(y_e, p_e),
        "calibration": calibration_summary(y_e, p_e),
        "grid": threshold_grid(y_e, p_e),
        "predictions": predictions,
    }