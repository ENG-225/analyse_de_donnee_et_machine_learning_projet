"""Profilage des données : types de variables, valeurs manquantes, doublons et valeurs aberrantes.

Toutes les fonctions sont pures (sans Streamlit) afin d'être testées facilement.
"""
from __future__ import annotations

import warnings

import pandas as pd

NUMERIC = "numérique"
CATEGORICAL = "catégorielle"
DATE = "date"
BOOLEAN = "booléenne"
TEXT = "textuelle"

CATEGORY_MAX_MODALITIES = 20
CATEGORY_MAX_RATIO = 0.05
SAMPLE_SIZE = 200
MIN_SUCCESS_RATE = 0.9
DATE_PATTERN = r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
BOOLEAN_VALUES = {"true", "false", "vrai", "faux", "oui", "non", "yes", "no"}

SUMMARY_COLUMNS = [
    "Variable",
    "Type",
    "Type pandas",
    "Valeurs manquantes",
    "% manquantes",
    "Valeurs distinctes",
    "Remarque",
]
OUTLIER_COLUMNS = [
    "Variable",
    "Valeurs aberrantes",
    "Pourcentage (%)",
    "Borne inférieure",
    "Borne supérieure",
]


def _looks_like_boolean(values: pd.Series) -> bool:
    uniques = {str(v).strip().lower() for v in values.unique()}
    return 1 <= len(uniques) <= 2 and uniques <= BOOLEAN_VALUES


def _looks_like_date(values: pd.Series) -> bool:
    sample = values.head(SAMPLE_SIZE).astype(str).str.strip()
    if sample.str.contains(DATE_PATTERN, regex=True).mean() < MIN_SUCCESS_RATE:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=True)
    return parsed.notna().mean() >= MIN_SUCCESS_RATE


def infer_variable_type(series: pd.Series) -> str:
    """Détermine le type statistique d'une variable : numérique, catégorielle, date, booléenne ou textuelle."""
    if pd.api.types.is_bool_dtype(series):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return DATE
    if pd.api.types.is_numeric_dtype(series):
        return NUMERIC

    non_null = series.dropna()
    if non_null.empty:
        return TEXT
    if _looks_like_boolean(non_null):
        return BOOLEAN
    if _looks_like_date(non_null):
        return DATE
    n_unique = non_null.nunique()
    if n_unique <= CATEGORY_MAX_MODALITIES or n_unique / len(non_null) <= CATEGORY_MAX_RATIO:
        return CATEGORICAL
    return TEXT


def infer_types(df: pd.DataFrame) -> pd.Series:
    """Retourne le type de chaque variable, indexé par le nom de la colonne."""
    return pd.Series(
        {col: infer_variable_type(df[col]) for col in df.columns},
        dtype="object",
        name="Type",
    )


def missing_by_column(df: pd.DataFrame) -> pd.DataFrame:
    """Nombre et pourcentage de valeurs manquantes par variable, triés par nombre décroissant."""
    total = max(len(df), 1)
    result = pd.DataFrame({
        "Variable": df.columns,
        "Valeurs manquantes": df.isna().sum().to_numpy(),
    })
    result["Pourcentage (%)"] = (result["Valeurs manquantes"] / total * 100).round(2)
    return result.sort_values("Valeurs manquantes", ascending=False).reset_index(drop=True)


def count_duplicates(df: pd.DataFrame) -> int:
    """Nombre de lignes dupliquées (la première occurrence n'est pas comptée)."""
    return int(df.duplicated().sum())


def duplicated_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Toutes les lignes appartenant à un groupe de doublons."""
    return df[df.duplicated(keep=False)]


def iqr_bounds(series: pd.Series) -> tuple[float, float] | None:
    """Bornes de Tukey (Q1 - 1,5 IQR ; Q3 + 1,5 IQR), ou None si non calculables."""
    clean = series.dropna()
    if clean.empty:
        return None
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return None
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def outlier_mask(series: pd.Series) -> pd.Series:
    """Masque booléen des valeurs situées hors des bornes de Tukey."""
    bounds = iqr_bounds(series)
    if bounds is None:
        return pd.Series(False, index=series.index)
    low, high = bounds
    return (series < low) | (series > high)


def outliers_summary(df: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    """Résumé des valeurs aberrantes pour chaque variable numérique."""
    rows = []
    for col in types[types == NUMERIC].index:
        series = df[col]
        mask = outlier_mask(series)
        bounds = iqr_bounds(series)
        rows.append({
            "Variable": col,
            "Valeurs aberrantes": int(mask.sum()),
            "Pourcentage (%)": round(float(mask.mean()) * 100, 2) if len(series) else 0.0,
            "Borne inférieure": round(bounds[0], 4) if bounds else None,
            "Borne supérieure": round(bounds[1], 4) if bounds else None,
        })
    return pd.DataFrame(rows, columns=OUTLIER_COLUMNS)


def _remark(var_type: str, n_missing: int, n_distinct: int, n_rows: int) -> str:
    n_valid = n_rows - n_missing
    if n_valid == 0:
        return "entièrement vide"
    if n_distinct <= 1:
        return "constante"
    if var_type in (CATEGORICAL, TEXT) and n_valid >= 10 and n_distinct == n_valid:
        return "identifiant probable"
    return ""


def variable_summary(df: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    """Tableau récapitulatif par variable, avec remarques sur les variables potentiellement inutiles."""
    n_rows = len(df)
    rows = []
    for col in df.columns:
        series = df[col]
        n_missing = int(series.isna().sum())
        n_distinct = int(series.nunique(dropna=True))
        rows.append({
            "Variable": col,
            "Type": types[col],
            "Type pandas": str(series.dtype),
            "Valeurs manquantes": n_missing,
            "% manquantes": round(n_missing / n_rows * 100, 2) if n_rows else 0.0,
            "Valeurs distinctes": n_distinct,
            "Remarque": _remark(types[col], n_missing, n_distinct, n_rows),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def dashboard_summary(df: pd.DataFrame, types: pd.Series) -> dict:
    """Indicateurs globaux affichés sur le tableau de bord."""
    total_cells = df.shape[0] * df.shape[1]
    total_missing = int(df.isna().sum().sum())
    outliers = outliers_summary(df, types)
    return {
        "n_lignes": int(df.shape[0]),
        "n_colonnes": int(df.shape[1]),
        "doublons": count_duplicates(df),
        "manquantes_total": total_missing,
        "pct_manquantes": round(total_missing / total_cells * 100, 2) if total_cells else 0.0,
        "aberrantes_total": int(outliers["Valeurs aberrantes"].sum()),
        "repartition_types": types.value_counts(),
    }