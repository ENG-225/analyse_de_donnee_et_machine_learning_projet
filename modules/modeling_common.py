"""Outils communs aux modèles : découpage, encodage et prétraitement sans fuite de données.

Règle : médianes, modes, catégories et moyennes/écarts-types sont calculés sur les
données d'entraînement uniquement, puis appliqués aux données de test.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MIN_ROWS = 20
MIN_TRAIN = 10
MIN_TEST = 5
MAX_CATEGORIES = 50


class ModelingError(ValueError):
    """Modélisation impossible, avec un message destiné à l'utilisateur."""


@dataclass
class Encoder:
    numeric: list
    categorical: list
    medians: dict
    modes: dict
    categories: dict
    columns: list


def fit_encoder(X_train: pd.DataFrame, numeric, categorical) -> Encoder:
    """Apprend les paramètres de prétraitement sur l'entraînement uniquement.

    Encodage : une modalité de référence par variable catégorielle (la première),
    pour éviter la colinéarité parfaite des indicatrices.
    """
    medians = {}
    for col in numeric:
        median = pd.to_numeric(X_train[col], errors="coerce").median()
        if pd.isna(median):
            raise ModelingError(f"« {col} » ne contient aucune valeur numérique valide dans l'entraînement.")
        medians[col] = float(median)

    modes, categories = {}, {}
    for col in categorical:
        mode = X_train[col].mode(dropna=True)
        if mode.empty:
            raise ModelingError(f"« {col} » ne contient aucune valeur valide dans l'entraînement.")
        modes[col] = str(mode.iloc[0])
        levels = sorted(X_train[col].dropna().astype(str).unique())
        if len(levels) > MAX_CATEGORIES:
            raise ModelingError(
                f"« {col} » a {len(levels)} modalités (limite : {MAX_CATEGORIES}). Regroupez-les dans la page Nettoyage."
            )
        categories[col] = levels

    columns = list(numeric)
    for col in categorical:
        columns.extend(f"{col}[{level}]" for level in categories[col][1:])
    return Encoder(list(numeric), list(categorical), medians, modes, categories, columns)


def transform_encoder(enc: Encoder, X: pd.DataFrame) -> pd.DataFrame:
    """Applique l'encodage appris. Une modalité inconnue reçoit le codage de la référence."""
    out = {}
    for col in enc.numeric:
        out[col] = pd.to_numeric(X[col], errors="coerce").fillna(enc.medians[col]).astype(float).to_numpy()
    for col in enc.categorical:
        filled = X[col].fillna(enc.modes[col]).astype(str).to_numpy()
        for level in enc.categories[col][1:]:
            out[f"{col}[{level}]"] = (filled == level).astype(float)
    return pd.DataFrame(out, index=X.index, columns=enc.columns)


def split_frame(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int = SEED, stratify: bool = False):
    """Découpage entraînement/test. Retourne (X_train, X_test, y_train, y_test), test = None si test_size = 0."""
    if test_size <= 0:
        return X, None, y, None
    if not 0.05 <= test_size <= 0.5:
        raise ModelingError("La proportion de test doit être comprise entre 5 % et 50 %.")
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y if stratify else None,
        )
    except ValueError as exc:
        raise ModelingError(
            "Découpage impossible : vérifiez la proportion de test et les effectifs de chaque classe."
        ) from exc
    if len(y_tr) < MIN_TRAIN or len(y_te) < MIN_TEST:
        raise ModelingError("Le découpage laisse trop peu d'observations dans l'un des ensembles.")
    return X_tr, X_te, y_tr, y_te


def build_preprocessor(numeric, categorical, scale: bool) -> ColumnTransformer:
    """Pipeline scikit-learn : imputation médiane (+ standardisation) pour le numérique,
    imputation par le mode et encodage One-Hot pour le catégoriel."""
    transformers = []
    if numeric:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), list(numeric)))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            list(categorical),
        ))
    return ColumnTransformer(transformers, remainder="drop")