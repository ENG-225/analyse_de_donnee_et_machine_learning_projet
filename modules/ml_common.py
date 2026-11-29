"""Machine Learning avec scikit-learn : préparation, pipelines, validation croisée, réglage et comparaison.

Règles appliquées :
- le prétraitement est appris sur l'entraînement uniquement (pipeline) ;
- le meilleur modèle est choisi sur la validation croisée de l'entraînement, jamais sur le test ;
- les variables constantes sont écartées avant l'entraînement ;
- les catégories inconnues au moment de la prédiction sont ignorées (aucune erreur).
"""
from __future__ import annotations

from math import prod

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from modules.modeling_common import MIN_ROWS, MIN_TEST, MIN_TRAIN, SEED, ModelingError, build_preprocessor

REGRESSION = "regression"
CLASSIFICATION = "classification"
MAX_REGRESSION_LEVELS = 10
GRID_MAX_COMBINATIONS = 30
RANDOM_SEARCH_ITER = 20
PERMUTATION_REPEATS = 5

MODELS_BY_PROBLEM = {
    REGRESSION: {
        "gradient_boosting": "Gradient Boosting",
        "random_forest": "Random Forest",
        "elasticnet": "ElasticNet",
    },
    CLASSIFICATION: {
        "gradient_boosting": "Gradient Boosting",
        "random_forest": "Random Forest",
        "logistic": "Régression logistique (référence)",
    },
}
SCALED_MODELS = {"elasticnet", "logistic"}

DEFAULT_PARAMS = {
    "gradient_boosting": {
        "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3,
        "min_samples_split": 2, "min_samples_leaf": 1, "subsample": 1.0,
    },
    "random_forest": {
        "n_estimators": 200, "max_depth": None, "min_samples_split": 2,
        "min_samples_leaf": 1, "max_features": "sqrt", "bootstrap": True,
    },
    "elasticnet": {"alpha": 0.1, "l1_ratio": 0.5, "max_iter": 5000, "tol": 1e-4},
    "logistic": {"C": 1.0},
}

SEARCH_SPACE = {
    "gradient_boosting": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [2, 3, 5],
        "min_samples_leaf": [1, 5, 10],
    },
    "random_forest": {
        "n_estimators": [100, 300],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 5],
        "max_features": ["sqrt", "log2"],
    },
    "elasticnet": {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.1, 0.5, 0.9]},
    "logistic": {"C": [0.1, 1.0, 10.0]},
}


# ----- Type de problème et préparation -----

def detect_problem(series: pd.Series) -> str:
    """Régression si la cible est numérique avec beaucoup de valeurs distinctes, classification sinon."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if series.dropna().nunique() > MAX_REGRESSION_LEVELS:
            return REGRESSION
    return CLASSIFICATION


def scoring_options(problem: str, n_classes: int) -> dict:
    """Métriques proposées : clé = nom scikit-learn, valeur = (libellé, plus grand est meilleur)."""
    if problem == REGRESSION:
        return {
            "neg_root_mean_squared_error": ("RMSE", False),
            "neg_mean_absolute_error": ("MAE", False),
            "r2": ("R²", True),
        }
    options = {
        "accuracy": ("Accuracy", True),
        "balanced_accuracy": ("Précision équilibrée", True),
        "f1_macro": ("F1 macro", True),
    }
    if n_classes == 2:
        options.update({
            "f1": ("F1", True),
            "roc_auc": ("ROC-AUC", True),
            "average_precision": ("Average precision", True),
        })
    else:
        options["roc_auc_ovr"] = ("ROC-AUC (un contre tous)", True)
    return options


def display_score(scoring: str, raw: float) -> float:
    """Convertit le score scikit-learn (plus grand = meilleur) en valeur lisible (RMSE, MAE positifs)."""
    return -raw if scoring.startswith("neg_") else raw


def prepare_ml_data(df, target, numeric, categorical, problem, order_col=None):
    features = list(numeric) + list(categorical)
    if target in features:
        raise ModelingError("La variable cible ne peut pas être aussi une variable explicative.")
    if not features:
        raise ModelingError("Choisissez au moins une variable explicative.")

    keep = df[target].notna()
    if order_col:
        keep &= df[order_col].notna()

    if problem == REGRESSION:
        y_all = pd.to_numeric(df[target], errors="coerce")
        keep &= y_all.notna()
        y = y_all[keep].astype(float)
        classes = None
    else:
        labels = df[target].astype(str)
        classes = sorted(labels[keep].unique())
        if len(classes) < 2:
            raise ModelingError("La cible doit contenir au moins deux classes.")
        codes = {label: i for i, label in enumerate(classes)}
        y = labels[keep].map(codes).astype(int)

    X = df.loc[keep, features].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if len(y) < MIN_ROWS:
        raise ModelingError(f"Au moins {MIN_ROWS} observations sont nécessaires (il en reste {len(y)}).")
    order = df.loc[keep, order_col] if order_col else None
    removed = int(len(df) - keep.sum())
    return X, y, classes, order, removed


def split_ml(X, y, test_size: float, seed: int, stratify: bool, order=None):
    """Découpage train/test. Pour des données chronologiques : le test est la fin de la série, sans mélange."""
    if not 0.1 <= test_size <= 0.4:
        raise ModelingError("La proportion de test doit être comprise entre 10 % et 40 %.")

    if order is not None:
        idx = order.sort_values(kind="mergesort").index
        X, y = X.loc[idx], y.loc[idx]
        cut = int(round(len(y) * (1 - test_size)))
        X_tr, X_te = X.iloc[:cut], X.iloc[cut:]
        y_tr, y_te = y.iloc[:cut], y.iloc[cut:]
    else:
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, random_state=seed,
                stratify=y if stratify else None,
            )
        except ValueError as exc:
            raise ModelingError(
                "Découpage impossible : vérifiez la proportion de test et les effectifs de chaque classe."
            ) from exc

    if len(y_tr) < MIN_TRAIN or len(y_te) < MIN_TEST:
        raise ModelingError("Le découpage laisse trop peu d'observations dans l'un des ensembles.")
    return X_tr, X_te, y_tr, y_te


def active_features(X_train: pd.DataFrame, numeric, categorical):
    """Écarte les variables constantes sur l'entraînement (elles n'apportent aucune information)."""
    dropped, num, cat = [], [], []
    for col in numeric:
        (dropped if X_train[col].dropna().nunique() <= 1 else num).append(col)
    for col in categorical:
        (dropped if X_train[col].dropna().nunique() <= 1 else cat).append(col)
    if not num and not cat:
        raise ModelingError("Toutes les variables explicatives sont constantes sur l'entraînement.")
    return num, cat, dropped


# ----- Modèles et pipelines -----

def make_estimator(name: str, problem: str, params: dict, seed: int):
    if name == "gradient_boosting":
        common = dict(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            subsample=float(params["subsample"]),
            random_state=seed,
        )
        cls = GradientBoostingRegressor if problem == REGRESSION else GradientBoostingClassifier
        return cls(**common)

    if name == "random_forest":
        common = dict(
            n_estimators=int(params["n_estimators"]),
            max_depth=None if params["max_depth"] is None else int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            bootstrap=bool(params["bootstrap"]),
            random_state=seed,
            n_jobs=1,
        )
        cls = RandomForestRegressor if problem == REGRESSION else RandomForestClassifier
        return cls(**common)

    if name == "elasticnet":
        if problem != REGRESSION:
            raise ModelingError(
                "ElasticNet ne s'applique qu'à une cible numérique continue. "
                "Pour une cible catégorielle, utilisez la régression logistique."
            )
        return ElasticNet(
            alpha=float(params["alpha"]),
            l1_ratio=float(params["l1_ratio"]),
            max_iter=int(params["max_iter"]),
            tol=float(params["tol"]),
            random_state=seed,
        )

    if name == "logistic":
        if problem != CLASSIFICATION:
            raise ModelingError("La régression logistique ne s'applique qu'à une cible catégorielle.")
        return LogisticRegression(C=float(params["C"]), max_iter=5000)

    raise ModelingError(f"Modèle inconnu : {name}.")


def build_pipeline(name, problem, numeric, categorical, params, seed) -> Pipeline:
    """Pipeline complet : imputation, standardisation si nécessaire, encodage One-Hot, puis modèle."""
    prep = build_preprocessor(numeric, categorical, scale=name in SCALED_MODELS)
    return Pipeline([("prep", prep), ("model", make_estimator(name, problem, params, seed))])


def make_cv(problem: str, y_train: pd.Series, n_splits: int, seed: int, chronological: bool):
    if n_splits < 2:
        raise ModelingError("Le nombre de plis de validation croisée doit être au moins 2.")
    if chronological:
        return TimeSeriesSplit(n_splits=n_splits)
    if problem == REGRESSION:
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    smallest = int(y_train.value_counts().min())
    if smallest < n_splits:
        raise ModelingError(
            f"La classe la moins représentée compte {smallest} observation(s) dans l'entraînement : "
            "réduisez le nombre de plis."
        )
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# ----- Métriques -----

def regression_scores(y, pred) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mape = float(np.mean(np.abs((y - pred) / y)) * 100) if np.all(y != 0) else None
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R²": float(r2_score(y, pred)),
        "MAPE (%)": mape,
    }


def classification_scores(y, pred, proba, n_classes: int) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    average = "binary" if n_classes == 2 else "macro"
    if n_classes == 2:
        try:
            auc = float(roc_auc_score(y, proba[:, 1]))
        except ValueError:
            auc = float("nan")
    else:
        try:
            auc = float(roc_auc_score(y, proba, multi_class="ovr"))
        except ValueError:
            auc = float("nan")
    return {
        "Accuracy": float(accuracy_score(y, pred)),
        "Précision": float(precision_score(y, pred, average=average, zero_division=0)),
        "Rappel": float(recall_score(y, pred, average=average, zero_division=0)),
        "F1-score": float(f1_score(y, pred, average=average, zero_division=0)),
        "ROC-AUC": auc,
    }


# ----- Importances et interprétation -----

def permutation_table(model, X_te: pd.DataFrame, y_te, scoring: str, seed: int) -> pd.DataFrame:
    """Importance par permutation sur les variables d'origine : baisse du score quand on mélange une variable."""
    result = permutation_importance(
        model, X_te, y_te, scoring=scoring, n_repeats=PERMUTATION_REPEATS, random_state=seed,
    )
    table = pd.DataFrame({
        "Variable": list(X_te.columns),
        "Baisse moyenne du score": result.importances_mean,
        "Écart-type": result.importances_std,
    })
    return table.sort_values("Baisse moyenne du score", ascending=False).reset_index(drop=True)


def intrinsic_table(pipe) -> pd.DataFrame | None:
    """Importance propre au modèle (variables transformées) : impureté pour les arbres, coefficients pour les linéaires."""
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        label = "Importance (réduction d'impureté)"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        label = "|coefficient| moyen (échelle standardisée)"
    else:
        return None
    table = pd.DataFrame({"Variable transformée": names, label: values})
    return table.sort_values(label, ascending=False).reset_index(drop=True)


def shap_global_and_local(pipe, X_sample: pd.DataFrame, row: int = 0, max_rows: int = 200):
    """Interprétation SHAP facultative. Retourne None si SHAP n'est pas installé ou échoue."""
    try:
        import shap
    except ImportError:
        return None

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    sample = X_sample.head(max_rows)
    try:
        Xt = prep.transform(sample)
        names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
        values = np.asarray(shap.Explainer(model, Xt)(Xt).values, dtype=float)
    except Exception:
        return None
    if values.ndim == 3:
        values = values[:, :, -1]

    global_df = pd.DataFrame({
        "Variable transformée": names,
        "Importance moyenne |SHAP|": np.abs(values).mean(axis=0),
    }).sort_values("Importance moyenne |SHAP|", ascending=False).reset_index(drop=True)

    row = min(max(row, 0), len(values) - 1)
    local_df = pd.DataFrame({
        "Variable transformée": names,
        "Contribution SHAP": values[row],
    }).sort_values("Contribution SHAP", key=np.abs, ascending=False).reset_index(drop=True)
    return {"global": global_df, "local": local_df}


# ----- Entraînement d'un modèle -----

def train_model(name, problem, numeric, categorical, params, X_tr, y_tr, X_te, y_te, *,
                tune: bool, metric: str, cv, seed: int, n_classes: int) -> dict:
    pipe = build_pipeline(name, problem, numeric, categorical, params, seed)
    n_folds = cv.get_n_splits(X_tr, y_tr)

    if tune:
        space = {f"model__{key}": values for key, values in SEARCH_SPACE[name].items()}
        combos = prod(len(v) for v in space.values())
        if combos <= GRID_MAX_COMBINATIONS:
            search = GridSearchCV(pipe, space, cv=cv, scoring=metric, refit=True)
        else:
            search = RandomizedSearchCV(
                pipe, space, n_iter=RANDOM_SEARCH_ITER, cv=cv, scoring=metric,
                random_state=seed, refit=True,
            )
        search.fit(X_tr, y_tr)
        model = search.best_estimator_
        best = search.best_index_
        fold_scores = np.array([search.cv_results_[f"split{i}_test_score"][best] for i in range(n_folds)])
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        n_candidates = len(search.cv_results_["params"])
    else:
        fold_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=metric)
        model = pipe.fit(X_tr, y_tr)
        best_params = dict(params)
        n_candidates = 1

    pred = model.predict(X_te)
    proba = model.predict_proba(X_te) if problem == CLASSIFICATION else None
    if problem == REGRESSION:
        test_metrics = regression_scores(y_te, pred)
    else:
        test_metrics = classification_scores(y_te, pred, proba, n_classes)

    cv_mean_raw = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else float("nan")

    return {
        "name": name,
        "label": MODELS_BY_PROBLEM[problem][name],
        "pipe": model,
        "best_params": best_params,
        "n_candidates": n_candidates,
        "cv_mean_raw": cv_mean_raw,
        "cv_mean_display": display_score(metric, cv_mean_raw),
        "cv_std": cv_std,
        "test_metrics": test_metrics,
        "pred": pred,
        "proba": proba,
        "y_te": np.asarray(y_te),
        "importance_perm": permutation_table(model, X_te, y_te, metric, seed),
        "importance_intrinsic": intrinsic_table(model),
    }


def comparison_table(results: list[dict], metric: str, scoring_map: dict) -> pd.DataFrame:
    label, greater = scoring_map[metric]
    column = f"CV {label} (moyenne)"
    rows = []
    for r in results:
        row = {"Modèle": r["label"], column: r["cv_mean_display"], "CV écart-type": r["cv_std"]}
        row.update(r["test_metrics"])
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values(column, ascending=not greater).reset_index(drop=True)


# ----- Orchestration -----

def run_ml(df: pd.DataFrame, target: str, numeric, categorical, problem: str, models,
           params_by_model: dict, *, tune: bool, search_metric: str, test_size: float,
           n_splits: int, seed: int, stratify: bool, order_col: str | None = None) -> dict:
    if not models:
        raise ModelingError("Sélectionnez au moins un modèle.")
    available = MODELS_BY_PROBLEM[problem]
    unknown = [m for m in models if m not in available]
    if unknown:
        raise ModelingError(f"Modèle(s) non disponible(s) pour ce type de problème : {', '.join(unknown)}.")

    features_num = [c for c in numeric if c not in (target, order_col)]
    features_cat = [c for c in categorical if c not in (target, order_col)]

    X, y, classes, order, removed = prepare_ml_data(
        df, target, features_num, features_cat, problem, order_col,
    )
    n_classes = len(classes) if classes else 0
    do_stratify = stratify and problem == CLASSIFICATION and order is None
    X_tr, X_te, y_tr, y_te = split_ml(X, y, test_size, seed, do_stratify, order)

    if problem == CLASSIFICATION and y_te.nunique() < 2:
        raise ModelingError("Le jeu de test ne contient qu'une seule classe : augmentez la proportion de test.")

    num_a, cat_a, dropped = active_features(X_tr, features_num, features_cat)
    cols = num_a + cat_a
    X_tr, X_te = X_tr[cols], X_te[cols]

    scoring_map = scoring_options(problem, n_classes)
    if search_metric not in scoring_map:
        raise ModelingError("Métrique non disponible pour ce type de problème.")

    cv = make_cv(problem, y_tr, n_splits, seed, chronological=order is not None)

    results = []
    for name in models:
        params = params_by_model.get(name, DEFAULT_PARAMS[name])
        try:
            results.append(train_model(
                name, problem, num_a, cat_a, params, X_tr, y_tr, X_te, y_te,
                tune=tune, metric=search_metric, cv=cv, seed=seed, n_classes=n_classes,
            ))
        except ModelingError:
            raise
        except ValueError as exc:
            raise ModelingError(f"Entraînement impossible pour {available[name]} : {exc}") from exc

    comparison = comparison_table(results, search_metric, scoring_map)
    best = max(results, key=lambda r: r["cv_mean_raw"])

    return {
        "problem": problem,
        "target": target,
        "classes": classes,
        "n_classes": n_classes,
        "removed": removed,
        "dropped": dropped,
        "numeric": num_a,
        "categorical": cat_a,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "metric": search_metric,
        "metric_label": scoring_map[search_metric][0],
        "results": results,
        "comparison": comparison,
        "best": best,
        "search_metric": search_metric,
    }