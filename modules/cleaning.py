"""Nettoyage et préparation des données.

Chaque fonction reçoit un DataFrame et retourne un NOUVEAU DataFrame accompagné d'un
message décrivant l'opération. Le DataFrame reçu n'est jamais modifié, ce qui permet la
prévisualisation et l'annulation.

Remarque : les imputations sont calculées ici sur l'ensemble des données, à des fins
exploratoires. Pour la modélisation, elles seront ajustées uniquement sur les données
d'entraînement afin d'éviter toute fuite d'information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import KNNImputer

from modules.formula import evaluate_formula
from modules.profiling import iqr_bounds, outlier_mask

IMPUTATION_STRATEGIES = ("moyenne", "médiane", "mode")
OUTLIER_METHODS = ("supprimer", "plafonner", "remplacer par la médiane")
LOG_METHODS = ("log", "log1p")
TARGET_TYPES = ("numérique", "catégorielle", "date", "booléenne", "texte")
MAX_ONEHOT_MODALITIES = 50
TRUE_VALUES = {"true", "vrai", "oui", "yes", "1"}
FALSE_VALUES = {"false", "faux", "non", "no", "0"}


class CleaningError(ValueError):
    """Opération de nettoyage impossible, avec un message destiné à l'utilisateur."""


# ----- Vérifications internes -----

def _check_columns(df: pd.DataFrame, columns) -> list[str]:
    columns = list(columns or [])
    if not columns:
        raise CleaningError("Sélectionnez au moins une variable.")
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise CleaningError(f"Variable(s) introuvable(s) : {', '.join(map(str, unknown))}.")
    return columns


def _check_numeric(df: pd.DataFrame, columns: list[str]) -> None:
    not_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        raise CleaningError(
            f"Variable(s) non numérique(s) : {', '.join(map(str, not_numeric))}. "
            "Convertissez-les en numérique avant cette opération."
        )


def _check_new_name(df: pd.DataFrame, name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise CleaningError("Donnez un nom à la nouvelle variable.")
    if name in df.columns:
        raise CleaningError(f"La variable « {name} » existe déjà.")
    return name


# ----- Doublons et suppressions -----

def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    n = int(df.duplicated().sum())
    if n == 0:
        return df.copy(), "Aucun doublon à supprimer."
    return df.drop_duplicates().reset_index(drop=True), f"{n} doublon(s) supprimé(s)."


def drop_columns(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, str]:
    columns = _check_columns(df, columns)
    return df.drop(columns=columns), f"Variable(s) supprimée(s) : {', '.join(map(str, columns))}."


def drop_rows_with_missing(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, str]:
    columns = _check_columns(df, columns)
    result = df.dropna(subset=columns).reset_index(drop=True)
    n = len(df) - len(result)
    return result, f"{n} observation(s) supprimée(s) : valeur manquante dans {', '.join(map(str, columns))}."


def drop_columns_above_missing_ratio(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, str]:
    if not 0 <= threshold <= 100:
        raise CleaningError("Le seuil doit être compris entre 0 et 100 %.")
    pct = df.isna().mean() * 100
    to_drop = pct[pct > threshold].index.tolist()
    if not to_drop:
        return df.copy(), f"Aucune variable ne dépasse {threshold} % de valeurs manquantes."
    return (
        df.drop(columns=to_drop),
        f"Variable(s) supprimée(s), plus de {threshold} % manquantes : {', '.join(map(str, to_drop))}.",
    )


# ----- Valeurs manquantes -----

def impute_missing(df: pd.DataFrame, columns, strategy: str) -> tuple[pd.DataFrame, str]:
    """Imputation par moyenne, médiane (numériques uniquement) ou mode (toutes variables)."""
    columns = _check_columns(df, columns)
    if strategy not in IMPUTATION_STRATEGIES:
        raise CleaningError(f"Méthode inconnue : {strategy}.")

    result = df.copy()
    details = []
    for col in columns:
        series = df[col]
        n_missing = int(series.isna().sum())
        if n_missing == 0:
            continue
        if strategy == "mode":
            modes = series.mode(dropna=True)
            if modes.empty:
                raise CleaningError(f"« {col} » ne contient aucune valeur valide : le mode est impossible.")
            value = modes.iloc[0]
        else:
            if not pd.api.types.is_numeric_dtype(series):
                raise CleaningError(
                    f"La {strategy} ne s'applique qu'aux variables numériques ; « {col} » ne l'est pas. "
                    "Utilisez le mode."
                )
            value = series.mean() if strategy == "moyenne" else series.median()
            if pd.isna(value):
                raise CleaningError(f"« {col} » ne contient aucune valeur valide.")
        result[col] = series.fillna(value)
        details.append(f"{col} ({n_missing})")

    if not details:
        return result, "Aucune valeur manquante à imputer dans les variables choisies."
    return result, f"Valeurs manquantes imputées par {strategy} : {', '.join(details)}."


def impute_knn(df: pd.DataFrame, columns, n_neighbors: int) -> tuple[pd.DataFrame, str]:
    """Imputation KNN (scikit-learn) sur des variables numériques."""
    columns = _check_columns(df, columns)
    _check_numeric(df, columns)
    if not 1 <= n_neighbors <= 50:
        raise CleaningError("Le nombre de voisins doit être compris entre 1 et 50.")
    if df[columns].isna().all().any():
        raise CleaningError("Une variable ne contient que des valeurs manquantes : imputation KNN impossible.")

    n_missing = int(df[columns].isna().sum().sum())
    imputer = KNNImputer(n_neighbors=n_neighbors)
    values = imputer.fit_transform(df[columns].astype(float))
    result = df.copy()
    result[columns] = values
    return result, (
        f"Imputation KNN ({n_neighbors} voisins) de {n_missing} valeur(s) "
        f"dans {', '.join(map(str, columns))}."
    )


def replace_missing_with_value(df: pd.DataFrame, columns, value: str) -> tuple[pd.DataFrame, str]:
    columns = _check_columns(df, columns)
    if value is None or str(value).strip() == "":
        raise CleaningError("Indiquez la valeur de remplacement.")

    result = df.copy()
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            try:
                fill = float(str(value).replace(",", "."))
            except ValueError as exc:
                raise CleaningError(
                    f"« {value} » n'est pas un nombre valide pour la variable numérique « {col} »."
                ) from exc
        else:
            fill = str(value)
        result[col] = df[col].fillna(fill)
    return result, f"Valeurs manquantes remplacées par « {value} » dans {', '.join(map(str, columns))}."


# ----- Types et valeurs aberrantes -----

def _as_text(value):
    return value if pd.isna(value) else str(value)


def _to_boolean(value):
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.number)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return pd.NA


def convert_type(df: pd.DataFrame, column: str, target: str) -> tuple[pd.DataFrame, str]:
    column = _check_columns(df, [column])[0]
    if target not in TARGET_TYPES:
        raise CleaningError(f"Type cible inconnu : {target}.")

    series = df[column]
    if target == "numérique":
        converted = pd.to_numeric(series, errors="coerce")
    elif target == "date":
        converted = pd.to_datetime(series, errors="coerce", dayfirst=True, format="mixed")
    elif target == "booléenne":
        converted = series.map(_to_boolean).astype("boolean")
    else:  # catégorielle ou texte : valeurs textuelles, types objet
        converted = series.map(_as_text).astype("object")

    n_failed = int(converted.isna().sum() - series.isna().sum())
    result = df.copy()
    result[column] = converted
    message = f"« {column} » convertie en {target}."
    if n_failed > 0:
        message += f" {n_failed} valeur(s) non convertible(s) sont devenues manquantes."
    return result, message


def handle_outliers(df: pd.DataFrame, column: str, method: str) -> tuple[pd.DataFrame, str]:
    """Traitement des valeurs aberrantes selon la méthode de Tukey (bornes à 1,5 IQR)."""
    column = _check_columns(df, [column])[0]
    _check_numeric(df, [column])
    if method not in OUTLIER_METHODS:
        raise CleaningError(f"Méthode inconnue : {method}.")

    bounds = iqr_bounds(df[column])
    if bounds is None:
        raise CleaningError(
            f"Impossible de détecter les valeurs aberrantes de « {column} » : variance nulle ou données insuffisantes."
        )
    low, high = bounds
    mask = outlier_mask(df[column])
    n = int(mask.sum())
    if n == 0:
        return df.copy(), f"Aucune valeur aberrante détectée dans « {column} »."

    if method == "supprimer":
        result = df.loc[~mask].reset_index(drop=True)
        message = (
            f"{n} observation(s) supprimée(s) car « {column} » contenait une valeur aberrante. "
            "Ces lignes sont retirées pour toutes les variables."
        )
    elif method == "plafonner":
        result = df.copy()
        result[column] = df[column].astype(float).clip(low, high)
        message = f"{n} valeur(s) de « {column} » plafonnée(s) aux bornes [{low:.4g} ; {high:.4g}]."
    else:
        median = df.loc[~mask, column].median()
        result = df.copy()
        result[column] = df[column].astype(float)
        result.loc[mask, column] = median
        message = f"{n} valeur(s) aberrante(s) de « {column} » remplacée(s) par la médiane ({median:.4g})."
    return result, message


# ----- Mise à l'échelle -----

def standardize(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, str]:
    """Standardisation (z-score) : moyenne 0, écart-type 1."""
    columns = _check_columns(df, columns)
    _check_numeric(df, columns)
    result = df.copy()
    for col in columns:
        std = df[col].std()
        if pd.isna(std) or std == 0:
            raise CleaningError(f"« {col} » a une variance nulle : standardisation impossible.")
        result[col] = (df[col] - df[col].mean()) / std
    return result, f"Standardisation appliquée à : {', '.join(map(str, columns))}."


def normalize(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, str]:
    """Normalisation min-max : valeurs ramenées dans l'intervalle [0, 1]."""
    columns = _check_columns(df, columns)
    _check_numeric(df, columns)
    result = df.copy()
    for col in columns:
        low, high = df[col].min(), df[col].max()
        if pd.isna(low) or high == low:
            raise CleaningError(f"« {col} » n'a qu'une seule valeur : normalisation impossible.")
        result[col] = (df[col] - low) / (high - low)
    return result, f"Normalisation min-max appliquée à : {', '.join(map(str, columns))}."


# ----- Encodage et modalités -----

def encode_onehot(df: pd.DataFrame, columns, drop_original: bool = True) -> tuple[pd.DataFrame, str]:
    columns = _check_columns(df, columns)
    result = df.copy()
    created = []
    for col in columns:
        n_modalities = df[col].nunique(dropna=True)
        if n_modalities > MAX_ONEHOT_MODALITIES:
            raise CleaningError(
                f"« {col} » a {n_modalities} modalités, au-delà de la limite de {MAX_ONEHOT_MODALITIES}. "
                "Regroupez les modalités rares avant l'encodage."
            )
        dummies = pd.get_dummies(df[col].astype(object), prefix=col, dtype=int)
        clashes = [c for c in dummies.columns if c in result.columns]
        if clashes:
            raise CleaningError(f"Colonnes déjà existantes : {', '.join(map(str, clashes))}.")
        result = pd.concat([result, dummies], axis=1)
        if drop_original:
            result = result.drop(columns=col)
        created.append(f"{col} ({dummies.shape[1]} colonnes)")
    return result, (
        f"Encodage One-Hot de {', '.join(created)}. "
        "Les valeurs manquantes sont codées 0 dans toutes les colonnes créées."
    )


def encode_ordinal(df: pd.DataFrame, column: str, order) -> tuple[pd.DataFrame, str]:
    """Encodage ordinal : chaque modalité reçoit son rang dans l'ordre indiqué (0, 1, 2…)."""
    column = _check_columns(df, [column])[0]
    labels = [str(m).strip() for m in order if str(m).strip()]
    if len(labels) < 2:
        raise CleaningError("Indiquez au moins deux modalités, dans l'ordre souhaité.")
    if len(set(labels)) != len(labels):
        raise CleaningError("Les modalités doivent être uniques.")

    new_name = _check_new_name(df, f"{column}_ordinal")
    rank = {label: i for i, label in enumerate(labels)}
    series = df[column]
    codes = series.map(lambda v: rank.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan)
    unknown = int((series.notna() & codes.isna()).sum())

    result = df.copy()
    result[new_name] = codes.astype("Int64")
    message = (
        f"Variable « {new_name} » créée (ordre : {' < '.join(labels)}). "
        f"{unknown} valeur(s) absente(s) de la liste sont laissées vides."
    )
    return result, message


def rename_columns(df: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, str]:
    if not mapping:
        raise CleaningError("Indiquez au moins un renommage.")
    cleaned = {}
    for old, new in mapping.items():
        if old not in df.columns:
            raise CleaningError(f"Variable introuvable : {old}.")
        new = str(new).strip()
        if not new:
            raise CleaningError("Le nouveau nom ne peut pas être vide.")
        cleaned[old] = new

    new_names = [cleaned.get(c, c) for c in df.columns]
    if len(set(new_names)) != len(new_names):
        raise CleaningError("Deux variables porteraient le même nom après renommage.")

    changes = [f"« {o} » → « {n} »" for o, n in cleaned.items() if o != n]
    if not changes:
        return df.copy(), "Aucun nom modifié."
    result = df.copy()
    result.columns = new_names
    return result, f"Renommage : {', '.join(changes)}."


def recode_modalities(df: pd.DataFrame, column: str, mapping: dict) -> tuple[pd.DataFrame, str]:
    column = _check_columns(df, [column])[0]
    if not mapping:
        raise CleaningError("Indiquez au moins une correspondance ancienne = nouvelle.")

    series = df[column]

    def recode(value):
        if pd.isna(value):
            return value
        return mapping.get(str(value), value)

    result = df.copy()
    result[column] = series.map(recode)
    changed = int((result[column].astype(str) != series.astype(str)).sum())
    return result, f"{changed} observation(s) recodée(s) dans « {column} »."


# ----- Formules -----

def create_variable_from_formula(df: pd.DataFrame, name: str, formula: str) -> tuple[pd.DataFrame, str]:
    name = _check_new_name(df, name)
    values = evaluate_formula(formula, df)
    result = df.copy()
    result[name] = values
    n_empty = int(values.isna().sum())
    return result, (
        f"Variable « {name} » créée à partir de la formule {formula.strip()}. "
        f"{n_empty} valeur(s) non calculable(s) laissée(s) vide(s)."
    )


# ----- Transformations : logarithme et Box-Cox -----

def diagnose_transformation(series: pd.Series) -> dict:
    """Indique si les transformations logarithmiques et de Box-Cox sont applicables."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {
            "observations": 0, "minimum": None, "asymetrie": None,
            "log_possible": False, "log1p_possible": False, "boxcox_possible": False,
        }
    minimum = float(values.min())
    skew = float(stats.skew(values)) if len(values) > 2 else None
    return {
        "observations": int(len(values)),
        "minimum": minimum,
        "asymetrie": skew,
        "log_possible": minimum > 0,
        "log1p_possible": minimum >= 0,
        "boxcox_possible": minimum > 0 and len(values) >= 10 and values.nunique() >= 3,
    }


def log_transform(df: pd.DataFrame, columns, method: str) -> tuple[pd.DataFrame, str]:
    """Crée une variable transformée par log(x) ou log(1 + x), la variable d'origine est conservée."""
    columns = _check_columns(df, columns)
    _check_numeric(df, columns)
    if method not in LOG_METHODS:
        raise CleaningError(f"Méthode inconnue : {method}.")

    result = df.copy()
    created = []
    for col in columns:
        values = df[col].dropna()
        if method == "log" and (values <= 0).any():
            raise CleaningError(
                f"Le logarithme exige des valeurs strictement positives ; « {col} » en contient. "
                "Essayez log(1 + x)."
            )
        if method == "log1p" and (values < 0).any():
            raise CleaningError(f"log(1 + x) exige des valeurs positives ou nulles ; « {col} » en contient.")
        new_name = _check_new_name(result, f"{col}_{method}")
        result[new_name] = np.log(df[col]) if method == "log" else np.log1p(df[col])
        created.append(new_name)
    return result, f"Variable(s) créée(s) : {', '.join(created)} (variables d'origine conservées)."


def boxcox_transform(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, str]:
    """Transformation de Box-Cox ; le paramètre lambda estimé est indiqué dans le message."""
    column = _check_columns(df, [column])[0]
    _check_numeric(df, [column])
    values = df[column].dropna()
    if len(values) < 10:
        raise CleaningError("Au moins 10 observations valides sont nécessaires pour la transformation de Box-Cox.")
    if values.nunique() < 3:
        raise CleaningError("Au moins 3 valeurs distinctes sont nécessaires pour la transformation de Box-Cox.")
    if (values <= 0).any():
        raise CleaningError(
            f"Box-Cox exige des valeurs strictement positives ; « {column} » en contient."
        )

    transformed, lmbda = stats.boxcox(values.astype(float))
    new_name = _check_new_name(df, f"{column}_boxcox")
    result = df.copy()
    result[new_name] = np.nan
    result.loc[values.index, new_name] = transformed
    return result, f"Box-Cox appliqué à « {column} » (lambda estimé = {lmbda:.4f}). Variable créée : {new_name}."


# ----- Comparaison avant / après -----

def summary_comparison(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    def indicators(df: pd.DataFrame) -> dict:
        total = df.shape[0] * df.shape[1]
        missing = int(df.isna().sum().sum())
        return {
            "Observations": int(df.shape[0]),
            "Variables": int(df.shape[1]),
            "Doublons": int(df.duplicated().sum()),
            "Valeurs manquantes": missing,
            "% valeurs manquantes": round(missing / total * 100, 2) if total else 0.0,
        }

    avant, apres = indicators(before), indicators(after)
    return pd.DataFrame({
        "Indicateur": list(avant.keys()),
        "Avant": list(avant.values()),
        "Après": list(apres.values()),
    })


def column_changes(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in dict.fromkeys(list(before.columns) + list(after.columns)):
        in_before, in_after = col in before.columns, col in after.columns
        if in_before and in_after:
            status = "conservée"
        elif in_before:
            status = "supprimée"
        else:
            status = "ajoutée"
        rows.append({
            "Variable": col,
            "Statut": status,
            "Type avant": str(before[col].dtype) if in_before else "—",
            "Type après": str(after[col].dtype) if in_after else "—",
            "Manquantes avant": int(before[col].isna().sum()) if in_before else 0,
            "Manquantes après": int(after[col].isna().sum()) if in_after else 0,
        })
    return pd.DataFrame(rows)