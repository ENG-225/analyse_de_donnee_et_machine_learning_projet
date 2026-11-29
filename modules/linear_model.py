"""Régression linéaire classique : coefficients, inférence, diagnostics et sélection de variables.

Inférence : statsmodels (erreurs standards, p-values, intervalles de confiance, F).
Prédiction hors échantillon : scikit-learn (RMSE, MAE, R² sur le jeu de test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from modules.modeling_common import MIN_ROWS, ModelingError, fit_encoder, split_frame, transform_encoder

SELECTION_METHODS = ("aucune", "forward", "backward", "stepwise")
VIF_MODERATE = 5.0
VIF_HIGH = 10.0
MAX_SELECTION_FEATURES = 60


def prepare_linear_data(df: pd.DataFrame, target: str, numeric, categorical):
    features = list(numeric) + list(categorical)
    if target in features:
        raise ModelingError("La variable dépendante ne peut pas être aussi une variable explicative.")
    if not features:
        raise ModelingError("Choisissez au moins une variable explicative.")

    y = pd.to_numeric(df[target], errors="coerce")
    X = df[features].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    mask = y.notna() & X.notna().all(axis=1)
    removed = int(len(df) - mask.sum())
    X, y = X.loc[mask], y.loc[mask].astype(float)
    if len(y) < MIN_ROWS:
        raise ModelingError(f"Au moins {MIN_ROWS} observations complètes sont nécessaires (il en reste {len(y)}).")
    if y.nunique() < 2:
        raise ModelingError("La variable dépendante est constante : la régression n'a pas de sens.")
    return X, y, removed


def fit_ols(design: pd.DataFrame, y: pd.Series):
    if design.shape[1] >= len(y) - 1:
        raise ModelingError("Il y a trop de variables explicatives pour le nombre d'observations.")
    exog = sm.add_constant(design, has_constant="add")
    return sm.OLS(y.to_numpy(dtype=float), exog).fit()


def coefficient_table(model) -> pd.DataFrame:
    conf = model.conf_int()
    return pd.DataFrame({
        "Coefficient": model.params,
        "Erreur standard": model.bse,
        "t": model.tvalues,
        "p-value": model.pvalues,
        "IC 95 % inf.": conf[0],
        "IC 95 % sup.": conf[1],
    })


def global_metrics(model) -> dict:
    return {
        "R²": float(model.rsquared),
        "R² ajusté": float(model.rsquared_adj),
        "Statistique F": float(model.fvalue),
        "p-value du test F (significativité globale)": float(model.f_pvalue),
        "AIC": float(model.aic),
        "BIC": float(model.bic),
        "Observations": int(model.nobs),
        "ddl résiduels": int(model.df_resid),
    }


def residual_diagnostics(model) -> pd.DataFrame:
    influence = model.get_influence()
    return pd.DataFrame({
        "Valeur observée": np.asarray(model.model.endog),
        "Valeur prédite": np.asarray(model.fittedvalues),
        "Résidu": np.asarray(model.resid),
        "Résidu studentisé": np.asarray(influence.resid_studentized_internal),
        "Levier": np.asarray(influence.hat_matrix_diag),
        "Distance de Cook": np.asarray(influence.cooks_distance[0]),
    }, index=model.model.data.row_labels)


def cook_threshold(n: int) -> float:
    """Seuil usuel 4/n pour signaler une observation influente."""
    return 4 / n


def vif_label(value: float) -> str:
    if not np.isfinite(value):
        return "multicolinéarité parfaite"
    if value > VIF_HIGH:
        return "forte multicolinéarité"
    if value > VIF_MODERATE:
        return "multicolinéarité modérée"
    return "acceptable"


def vif_table(design: pd.DataFrame) -> pd.DataFrame:
    if design.shape[1] < 2:
        return pd.DataFrame(columns=["Variable", "VIF", "Interprétation"])
    exog = sm.add_constant(design, has_constant="add").to_numpy(dtype=float)
    rows = []
    for i, col in enumerate(design.columns, start=1):
        value = float(variance_inflation_factor(exog, i))
        rows.append({"Variable": col, "VIF": value, "Interprétation": vif_label(value)})
    return pd.DataFrame(rows)


def select_features(design: pd.DataFrame, y: pd.Series, method: str):
    """Sélection par AIC : forward, backward ou stepwise. Retourne (variables retenues, historique)."""
    if method == "aucune":
        return list(design.columns), []
    if design.shape[1] > MAX_SELECTION_FEATURES:
        raise ModelingError(
            f"La sélection automatique est limitée à {MAX_SELECTION_FEATURES} variables (indicatrices incluses)."
        )
    y_arr = y.to_numpy(dtype=float)
    n = len(y_arr)

    def aic_of(cols):
        if not cols:
            return sm.OLS(y_arr, np.ones((n, 1))).fit().aic
        exog = sm.add_constant(design[cols], has_constant="add")
        return sm.OLS(y_arr, exog).fit().aic

    all_cols = list(design.columns)
    steps = []

    if method == "backward":
        current = all_cols[:]
        current_aic = aic_of(current)
        improved = True
        while improved and current:
            improved = False
            best = None
            for col in current:
                trial = [c for c in current if c != col]
                value = aic_of(trial)
                if value < current_aic and (best is None or value < best[1]):
                    best = (col, value, trial)
            if best is not None:
                steps.append({"Action": "retirer", "Variable": best[0], "AIC": best[1]})
                current, current_aic = best[2], best[1]
                improved = True
        return current, steps

    current: list = []
    current_aic = aic_of(current)
    while True:
        best_add = None
        for col in all_cols:
            if col in current:
                continue
            trial = current + [col]
            value = aic_of(trial)
            if value < current_aic and (best_add is None or value < best_add[1]):
                best_add = (col, value, trial)
        if best_add is None:
            break
        current, current_aic = best_add[2], best_add[1]
        steps.append({"Action": "ajouter", "Variable": best_add[0], "AIC": current_aic})

        if method == "stepwise":
            removed = True
            while removed and current:
                removed = False
                best_rm = None
                for col in current:
                    trial = [c for c in current if c != col]
                    value = aic_of(trial)
                    if value < current_aic and (best_rm is None or value < best_rm[1]):
                        best_rm = (col, value, trial)
                if best_rm is not None:
                    current, current_aic = best_rm[2], best_rm[1]
                    steps.append({"Action": "retirer", "Variable": best_rm[0], "AIC": current_aic})
                    removed = True
    return current, steps


def predictive_metrics(model, design_test: pd.DataFrame, y_test: pd.Series) -> dict:
    exog = sm.add_constant(design_test, has_constant="add")
    pred = np.asarray(model.predict(exog), dtype=float)
    y = np.asarray(y_test, dtype=float)
    return {
        "metrics": {
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)),
            "R² (test)": float(r2_score(y, pred)),
        },
        "pred": pred,
        "y": y,
    }


def run_linear(df: pd.DataFrame, target: str, numeric, categorical, test_size: float,
               selection: str, seed: int = 42) -> dict:
    if selection not in SELECTION_METHODS:
        raise ModelingError(f"Méthode de sélection inconnue : {selection}.")

    X, y, removed = prepare_linear_data(df, target, numeric, categorical)
    X_tr, X_te, y_tr, y_te = split_frame(X, y, test_size, seed)

    enc = fit_encoder(X_tr, numeric, categorical)
    design_tr = transform_encoder(enc, X_tr)
    design_te = transform_encoder(enc, X_te) if X_te is not None else None

    selected, steps = select_features(design_tr, y_tr, selection)
    if not selected:
        raise ModelingError("Aucune variable explicative n'a été retenue par la sélection.")

    model = fit_ols(design_tr[selected], y_tr)
    result = {
        "model": model,
        "selected": selected,
        "steps": steps,
        "removed": removed,
        "n_train": len(y_tr),
        "n_test": 0 if y_te is None else len(y_te),
        "coef": coefficient_table(model),
        "global": global_metrics(model),
        "diagnostics": residual_diagnostics(model),
        "vif": vif_table(design_tr[selected]),
        "predictive": None,
        "n_original_features": len(numeric) + len(categorical),
    }
    if design_te is not None:
        result["predictive"] = predictive_metrics(model, design_te[selected], y_te)
    return result