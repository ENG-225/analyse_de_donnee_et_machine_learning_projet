"""Fonctions analytiques autorisées. Le LLM ne peut pas les appeler directement : le routeur les choisit.

Chaque fonction valide ses arguments, n'accède qu'au jeu de données actif ou aux résultats de session,
et retourne un dictionnaire simple (JSON), sans données brutes complètes.
"""
from __future__ import annotations

import inspect
from itertools import combinations

import numpy as np
import pandas as pd

from modules.bivariate import BivariateError, chi2_analysis, chi2_is_reliable, interpret_cramer, prepare_contingency
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC, missing_by_column, outliers_summary
from modules.univariate import UnivariateError, describe_numeric, numeric_values

MAX_CORR_VARIABLES = 30
MAX_LEVELS = 30
MAX_TOP = 50
RESULT_KEYS = {"gcmp": "gcmp_output", "ml": "ml_output", "dl": "dl_output"}


class ToolError(ValueError):
    """Calcul impossible. Le message est destiné à l'utilisateur."""


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    return obj


def _variable(df: pd.DataFrame, name: str) -> str:
    if name not in df.columns:
        raise ToolError(f"La variable « {name} » n'existe pas dans le jeu de données.")
    return name


def _numeric(df: pd.DataFrame, types: pd.Series, name: str) -> str:
    _variable(df, name)
    if types[name] != NUMERIC:
        raise ToolError(f"« {name} » n'est pas numérique : cette analyse ne s'applique qu'aux variables numériques.")
    return name


def _categorical(df: pd.DataFrame, types: pd.Series, name: str) -> str:
    _variable(df, name)
    if types[name] not in (CATEGORICAL, BOOLEAN):
        raise ToolError(f"« {name} » n'est pas catégorielle : cette analyse ne s'applique qu'aux variables catégorielles.")
    return name


# ----- Outils -----

def dataset_overview(df, types):
    return {
        "méthode": "dimensions et valeurs manquantes calculées directement sur le jeu de données actif",
        "lignes": int(len(df)),
        "colonnes": int(df.shape[1]),
        "répartition_des_types": {str(k): int(v) for k, v in types.value_counts().items()},
        "doublons": int(df.duplicated().sum()),
        "pourcentage_valeurs_manquantes": round(float(df.isna().mean().mean() * 100), 2),
        "observations_complètes": int(len(df.dropna())),
    }


def variable_types(df, types):
    return {"variables": [{"nom": str(c), "type": str(types[c])} for c in df.columns]}


def missing_summary(df, types, top: int = 10):
    if not 1 <= int(top) <= MAX_TOP:
        raise ToolError(f"Le nombre de variables affichées doit être compris entre 1 et {MAX_TOP}.")
    table = missing_by_column(df).head(int(top))
    return {
        "méthode": "comptage des valeurs manquantes par variable",
        "variables": [
            {"nom": str(r["Variable"]), "manquantes": int(r["Valeurs manquantes"]),
             "pourcentage": float(r["Pourcentage (%)"])}
            for _, r in table.iterrows()
        ],
    }


def describe_variable(df, types, variable: str):
    _numeric(df, types, variable)
    try:
        desc = describe_numeric(df[variable])
    except UnivariateError as exc:
        raise ToolError(str(exc)) from None
    return {
        "variable": variable,
        "méthode": "statistiques descriptives calculées avec pandas (valeurs manquantes exclues)",
        "observations_utilisées": desc["Effectif"],
        "valeurs_manquantes": desc["Valeurs manquantes"],
        "moyenne": desc["Moyenne"],
        "médiane": desc["Médiane"],
        "écart_moyenne_médiane": desc["Moyenne"] - desc["Médiane"],
        "écart_type": desc["Écart-type"],
        "minimum": desc["Minimum"],
        "maximum": desc["Maximum"],
        "q1": desc["Premier quartile (Q1)"],
        "q3": desc["Troisième quartile (Q3)"],
        "asymétrie": desc["Coefficient d'asymétrie"],
        "aplatissement_excès": desc["Coefficient d'aplatissement (excès)"],
    }


def most_dispersed(df, types):
    rows = []
    for col in df.columns:
        if types[col] != NUMERIC:
            continue
        values = numeric_values(df[col])
        if len(values) > 1 and values.mean() != 0:
            cv = float(values.std(ddof=1) / abs(values.mean()))
            rows.append((str(col), cv, len(values)))
    if not rows:
        raise ToolError("Aucune variable numérique avec une moyenne non nulle : la dispersion relative n'est pas calculable.")
    rows.sort(key=lambda r: r[1], reverse=True)
    return {
        "méthode": "coefficient de variation = écart-type / |moyenne| (sans unité, donc comparable entre variables)",
        "classement": [{"variable": v, "coefficient_de_variation": round(cv, 4), "observations": n}
                       for v, cv, n in rows[:5]],
    }


def outliers(df, types):
    table = outliers_summary(df, types)
    return {
        "méthode": "règle de Tukey : hors de [Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR]",
        "variables": [
            {"nom": str(r["Variable"]), "valeurs_aberrantes": int(r["Valeurs aberrantes"]),
             "pourcentage": float(r["Pourcentage (%)"])}
            for _, r in table.iterrows()
        ],
        "remarque": "Une valeur signalée doit être vérifiée avant d'être retirée.",
    }


def correlations(df, types, top: int = 5):
    if not 1 <= int(top) <= MAX_TOP:
        raise ToolError(f"Le nombre de paires affichées doit être compris entre 1 et {MAX_TOP}.")
    numeric = [c for c in df.columns if types[c] == NUMERIC]
    if len(numeric) < 2:
        raise ToolError("Il faut au moins deux variables numériques pour calculer des corrélations.")
    truncated = len(numeric) > MAX_CORR_VARIABLES
    numeric = numeric[:MAX_CORR_VARIABLES]

    pairs = []
    for a, b in combinations(numeric, 2):
        pair = pd.DataFrame({a: pd.to_numeric(df[a], errors="coerce"), b: pd.to_numeric(df[b], errors="coerce")}).dropna()
        if len(pair) >= 3 and pair[a].nunique() > 1 and pair[b].nunique() > 1:
            pairs.append({"variables": [str(a), str(b)], "r_pearson": round(float(pair[a].corr(pair[b])), 4),
                          "observations": int(len(pair))})
    pairs.sort(key=lambda p: abs(p["r_pearson"]), reverse=True)
    result = {
        "méthode": "corrélation de Pearson sur les paires d'observations complètes",
        "paires": pairs[: int(top)],
        "avertissement": "Une corrélation ne démontre pas une relation causale.",
    }
    if truncated:
        result["limite"] = f"Seules les {MAX_CORR_VARIABLES} premières variables numériques ont été analysées."
    return result


def class_balance(df, types, variable: str):
    _categorical(df, types, variable)
    counts = df[variable].dropna().astype(str).value_counts()
    if len(counts) > MAX_LEVELS:
        raise ToolError(f"« {variable} » a {len(counts)} modalités : la répartition n'est pas affichée.")
    if counts.empty:
        raise ToolError(f"« {variable} » ne contient aucune valeur valide.")
    shares = counts / counts.sum()
    return {
        "variable": variable,
        "méthode": "effectifs et pourcentages par modalité (valeurs manquantes exclues)",
        "observations_utilisées": int(counts.sum()),
        "modalités": [{"modalité": str(k), "effectif": int(v), "pourcentage": round(float(shares[k] * 100), 2)}
                      for k, v in counts.items()],
        "déséquilibre_signalé": bool(shares.min() < 0.10),
    }


def contingency(df, types, variable_a: str, variable_b: str):
    _categorical(df, types, variable_a)
    _categorical(df, types, variable_b)
    if variable_a == variable_b:
        raise ToolError("Choisissez deux variables différentes.")
    try:
        table, n_missing = prepare_contingency(df, variable_a, variable_b)
        chi = chi2_analysis(table)
    except BivariateError as exc:
        raise ToolError(str(exc)) from None
    return {
        "méthode": "tableau de contingence et test du khi-deux d'indépendance",
        "variables": [variable_a, variable_b],
        "observations_utilisées": int(table.values.sum()),
        "observations_exclues_pour_valeur_manquante": int(n_missing),
        "khi_deux": round(chi["chi2"], 4),
        "ddl": chi["ddl"],
        "p_value": chi["p"],
        "V_de_cramer": round(chi["V"], 4),
        "force_de_l_association": interpret_cramer(chi["V"]),
        "conditions_du_khi_deux_respectees": bool(chi2_is_reliable(chi)),
    }


def model_results(df, types, extras=None, source: str = "gcmp"):
    if source not in RESULT_KEYS:
        raise ToolError("Source de résultats inconnue : utilisez gcmp, ml ou dl.")
    state = (extras or {}).get(RESULT_KEYS[source])
    if not state:
        raise ToolError(
            "Aucun résultat de modèle n'est disponible dans cette session. Lancez l'analyse dans la page "
            "correspondante, puis reposez votre question."
        )
    if source == "gcmp":
        return {
            "protocole": "découpage unique entraînement / validation / test, identique pour tous les modèles",
            "métrique_de_sélection": state["metric"],
            "modèles": [
                {"modèle": r["label"], "statut": r["status"],
                 "validation": r["main_values"]["val"], "test": r["main_values"]["test"]}
                for r in state["results"]
            ],
            "meilleur_modèle_selon_la_validation": state["best"]["label"] if state["best"] else None,
        }
    if source == "ml":
        return {
            "métrique": state["metric_label"],
            "type_de_problème": state["problem"],
            "tableau": state["comparison"].round(4).to_dict(orient="records"),
            "meilleur_modèle": state["best"]["label"],
            "hyperparamètres_du_meilleur_modèle": state["best"]["best_params"],
        }
    return {
        "modèle": "réseau de neurones (Keras)",
        "métriques_test": state["evaluation"]["metrics"],
        "référence_naïve": state["baseline"],
        "époques_exécutées": state["train_info"]["epochs_run"],
        "meilleure_époque": state["train_info"]["best_epoch"],
        "architecture_couches_cachées": state["meta"]["architecture"],
    }


TOOLS = {
    "dataset_overview": dataset_overview,
    "variable_types": variable_types,
    "missing_summary": missing_summary,
    "describe_variable": describe_variable,
    "most_dispersed": most_dispersed,
    "outliers": outliers,
    "correlations": correlations,
    "class_balance": class_balance,
    "contingency": contingency,
    "model_results": model_results,
}


def run_tool(name: str, df: pd.DataFrame, types: pd.Series, extras: dict | None = None, **kwargs) -> dict:
    """Exécute un outil autorisé après validation stricte des arguments."""
    if name not in TOOLS:
        raise ToolError("Outil non autorisé.")
    func = TOOLS[name]
    parameters = set(inspect.signature(func).parameters) - {"df", "types", "extras"}
    unexpected = set(kwargs) - parameters
    if unexpected:
        raise ToolError(f"Arguments non autorisés : {', '.join(sorted(unexpected))}.")
    call_kwargs = dict(kwargs)
    if "extras" in inspect.signature(func).parameters:
        call_kwargs["extras"] = extras
    try:
        result = func(df, types, **call_kwargs)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Le calcul n'a pas pu être effectué : {type(exc).__name__}.") from None
    return _clean(result)