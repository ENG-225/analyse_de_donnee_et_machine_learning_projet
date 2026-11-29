"""Analyse univariée : statistiques descriptives, tests de normalité et tables de fréquences.

Les fonctions sont pures (sans Streamlit) : elles reçoivent une Series et retournent des
résultats. Les graphiques sont dans modules/charts.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

ALPHA = 0.05
MISSING_LABEL = "(manquant)"
SHAPIRO_MIN_OBS = 3
SHAPIRO_MAX_OBS = 5000
LILLIEFORS_MIN_OBS = 4
DAGOSTINO_MIN_OBS = 8
ANDERSON_LEVEL = 5.0
LARGE_SAMPLE = 1000
SAMPLE_SEED = 42
NULL_HYPOTHESIS = "La variable suit une loi normale"
SORT_OPTIONS = ("effectif", "modalite")


class UnivariateError(ValueError):
    """Analyse impossible, avec un message destiné à l'utilisateur."""


# ----- Variables numériques : statistiques descriptives -----

def numeric_values(series: pd.Series) -> pd.Series:
    """Valeurs numériques valides, sans valeurs manquantes."""
    return pd.to_numeric(series, errors="coerce").dropna().astype(float)


def describe_numeric(series: pd.Series) -> dict:
    """Statistiques descriptives complètes d'une variable numérique."""
    values = numeric_values(series)
    if values.empty:
        raise UnivariateError("Cette variable ne contient aucune valeur numérique valide.")

    n_total = int(len(series))
    n_valid = int(len(values))
    modes = values.mode()
    q1, q3 = (float(x) for x in values.quantile([0.25, 0.75]))
    minimum, maximum = float(values.min()), float(values.max())

    return {
        "Effectif": n_valid,
        "Valeurs manquantes": n_total - n_valid,
        "Valeurs distinctes": int(values.nunique()),
        "Moyenne": float(values.mean()),
        "Médiane": float(values.median()),
        "Mode": float(modes.iloc[0]),
        "Nombre de modes": int(len(modes)),
        "Minimum": minimum,
        "Maximum": maximum,
        "Étendue": maximum - minimum,
        "Variance": float(values.var(ddof=1)) if n_valid > 1 else float("nan"),
        "Écart-type": float(values.std(ddof=1)) if n_valid > 1 else float("nan"),
        "Premier quartile (Q1)": q1,
        "Troisième quartile (Q3)": q3,
        "Intervalle interquartile (IQR)": q3 - q1,
        "Coefficient d'asymétrie": float(values.skew()) if n_valid > 2 else float("nan"),
        "Coefficient d'aplatissement (excès)": float(values.kurt()) if n_valid > 3 else float("nan"),
    }


def interpret_skewness(value: float) -> str:
    """Explication en français du coefficient d'asymétrie (seuils indicatifs)."""
    if value is None or np.isnan(value):
        return "Non calculable (effectif insuffisant)."
    if abs(value) < 0.5:
        return "Distribution approximativement symétrique."
    intensity = "modérément" if abs(value) < 1 else "fortement"
    side = "à droite (queue vers les valeurs élevées)" if value > 0 else "à gauche (queue vers les valeurs faibles)"
    return f"Distribution {intensity} asymétrique {side}."


def interpret_kurtosis(value: float) -> str:
    """Explication en français de l'aplatissement en excès, par rapport à la loi normale (seuils indicatifs)."""
    if value is None or np.isnan(value):
        return "Non calculable (effectif insuffisant)."
    if abs(value) < 1:
        return "Aplatissement proche de celui d'une loi normale."
    if value > 0:
        return "Distribution plus pointue que la loi normale, avec des valeurs extrêmes plus fréquentes."
    return "Distribution plus aplatie que la loi normale."


# ----- Tests de normalité -----

def _decision_from_p(p_value: float) -> str:
    return "rejetée" if p_value < ALPHA else "non rejetée"


def _not_applicable(name: str, reason: str) -> dict:
    return {
        "Test": name,
        "Hypothèse nulle (H0)": NULL_HYPOTHESIS,
        "Applicable": False,
        "Statistique": None,
        "Valeur de la statistique": None,
        "p-value": None,
        "Décision": "non applicable",
        "Observations utilisées": 0,
        "Remarque": reason,
    }


def _applicable(name, null_hypothesis, stat_label, stat, p_value, n_obs, decision, remark="") -> dict:
    return {
        "Test": name,
        "Hypothèse nulle (H0)": null_hypothesis,
        "Applicable": True,
        "Statistique": stat_label,
        "Valeur de la statistique": float(stat),
        "p-value": None if p_value is None else float(p_value),
        "Décision": decision,
        "Observations utilisées": int(n_obs),
        "Remarque": remark,
    }


def shapiro_test(values: pd.Series) -> dict:
    """Shapiro-Wilk. Limité à 5 000 observations : au-delà, un échantillon aléatoire est utilisé."""
    name = "Shapiro-Wilk"
    if len(values) < SHAPIRO_MIN_OBS:
        return _not_applicable(name, f"Au moins {SHAPIRO_MIN_OBS} observations sont nécessaires.")
    if values.nunique() < 2:
        return _not_applicable(name, "Variable constante : le test n'est pas applicable.")

    sample, remark = values, ""
    if len(values) > SHAPIRO_MAX_OBS:
        sample = values.sample(SHAPIRO_MAX_OBS, random_state=SAMPLE_SEED)
        remark = f"Test calculé sur un échantillon aléatoire de {SHAPIRO_MAX_OBS} observations (limite du test)."

    stat, p_value = stats.shapiro(sample.to_numpy())
    return _applicable(name, NULL_HYPOTHESIS, "W", stat, p_value, len(sample),
                       _decision_from_p(p_value), remark)


def lilliefors_test(values: pd.Series) -> dict:
    """Lilliefors : Kolmogorov-Smirnov corrigé pour une loi normale dont les paramètres sont estimés."""
    name = "Lilliefors (paramètres estimés)"
    if len(values) < LILLIEFORS_MIN_OBS:
        return _not_applicable(name, f"Au moins {LILLIEFORS_MIN_OBS} observations sont nécessaires.")
    if values.nunique() < 2:
        return _not_applicable(name, "Variable constante : le test n'est pas applicable.")

    stat, p_value = lilliefors(values.to_numpy(), dist="norm")
    return _applicable(
        name, NULL_HYPOTHESIS, "D (Kolmogorov-Smirnov)", stat, p_value, len(values),
        _decision_from_p(p_value),
        "Moyenne et écart-type estimés sur les données : c'est la version correcte du test "
        "de Kolmogorov-Smirnov dans ce cas.",
    )


def ks_reference_test(values: pd.Series, reference_mu: float, reference_sigma: float) -> dict:
    """Kolmogorov-Smirnov contre une loi normale dont les paramètres sont fixés à l'avance."""
    name = "Kolmogorov-Smirnov (référence fixée)"
    if reference_sigma is None or reference_sigma <= 0:
        return _not_applicable(name, "L'écart-type de référence doit être strictement positif.")
    if len(values) < 1:
        return _not_applicable(name, "Aucune observation disponible.")

    null = f"La variable suit une loi normale de moyenne {reference_mu:g} et d'écart-type {reference_sigma:g}"
    stat, p_value = stats.kstest(values.to_numpy(), "norm", args=(reference_mu, reference_sigma))
    return _applicable(
        name, null, "D (Kolmogorov-Smirnov)", stat, p_value, len(values),
        _decision_from_p(p_value),
        "Valable uniquement si la moyenne et l'écart-type de référence viennent d'une source "
        "extérieure aux données.",
    )


def dagostino_test(values: pd.Series) -> dict:
    """D'Agostino-Pearson : combine asymétrie et aplatissement."""
    name = "D'Agostino-Pearson"
    if len(values) < DAGOSTINO_MIN_OBS:
        return _not_applicable(name, f"Au moins {DAGOSTINO_MIN_OBS} observations sont nécessaires.")
    if values.nunique() < 2:
        return _not_applicable(name, "Variable constante : le test n'est pas applicable.")

    stat, p_value = stats.normaltest(values.to_numpy())
    return _applicable(name, NULL_HYPOTHESIS, "K²", stat, p_value, len(values),
                       _decision_from_p(p_value))


def anderson_test(values: pd.Series) -> dict:
    """Anderson-Darling : pas de p-value directe, la statistique est comparée à la valeur critique à 5 %."""
    name = "Anderson-Darling"
    if len(values) < 3:
        return _not_applicable(name, "Au moins 3 observations sont nécessaires.")
    if values.nunique() < 2:
        return _not_applicable(name, "Variable constante : le test n'est pas applicable.")

    result = stats.anderson(values.to_numpy(), dist="norm")
    levels = np.asarray(result.significance_level, dtype=float)
    critical_values = np.asarray(result.critical_values, dtype=float)
    index = int(np.argmin(np.abs(levels - ANDERSON_LEVEL)))
    critical = float(critical_values[index])
    decision = "rejetée" if result.statistic > critical else "non rejetée"
    remark = (
        f"Pas de p-value directe : la statistique ({result.statistic:.3f}) est comparée "
        f"à la valeur critique à 5 % ({critical:.3f})."
    )
    return _applicable(name, NULL_HYPOTHESIS, "A²", result.statistic, None, len(values), decision, remark)


def run_normality_tests(values: pd.Series, reference_mu: float | None = None,
                        reference_sigma: float | None = None) -> list[dict]:
    """Lance les tests de normalité applicables.

    Kolmogorov-Smirnov n'est ajouté que si l'utilisateur fournit une référence extérieure.
    """
    tests = [
        shapiro_test(values),
        lilliefors_test(values),
        dagostino_test(values),
        anderson_test(values),
    ]
    if reference_mu is not None and reference_sigma is not None:
        tests.insert(2, ks_reference_test(values, reference_mu, reference_sigma))
    return tests


def normality_conclusion(tests: list[dict], n_obs: int) -> str:
    """Synthèse en français. Elle ne conclut jamais à la normalité sur la seule base d'un test."""
    applicable = [t for t in tests if t["Applicable"]]
    if not applicable:
        return "Aucun test n'est applicable à cette variable : la normalité ne peut pas être évaluée."

    rejected = [t for t in applicable if t["Décision"] == "rejetée"]
    total = len(applicable)
    if not rejected:
        verdict = (
            f"Aucun des {total} test(s) applicable(s) ne rejette la normalité au seuil de 5 %. "
            "Cela ne prouve pas que la variable est normale : un test peut manquer un écart réel, "
            "surtout sur un petit échantillon."
        )
    elif len(rejected) == total:
        verdict = (
            f"Les {total} test(s) applicable(s) rejettent la normalité au seuil de 5 %. "
            "Ce rejet peut venir d'une asymétrie, de valeurs aberrantes ou de la taille de l'échantillon."
        )
    else:
        verdict = (
            f"Les tests divergent : {len(rejected)} sur {total} rejettent la normalité. "
            "La conclusion dépend donc de la méthode choisie."
        )

    notes = []
    if n_obs > LARGE_SAMPLE:
        notes.append(
            "Avec un grand effectif, les tests détectent de très petits écarts, "
            "sans forcément d'importance pratique."
        )
    notes.append("Confrontez cette conclusion au QQ-plot et à l'histogramme avant de décider.")
    return " ".join([verdict] + notes)


# ----- Variables catégorielles : tables de fréquences -----

def frequency_table(
    series: pd.Series,
    include_missing: bool = False,
    sort_by: str = "effectif",
    modalities: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Effectifs, fréquences et effectifs cumulés de chaque modalité.

    Les pourcentages sont calculés sur l'ensemble des observations, même si
    seules certaines modalités sont affichées.
    """
    if sort_by not in SORT_OPTIONS:
        raise UnivariateError(f"Tri inconnu : {sort_by}.")

    if include_missing:
        labels = series.astype(object).where(series.notna(), MISSING_LABEL).astype(str)
    else:
        labels = series.dropna().astype(str)
    if labels.empty:
        raise UnivariateError("Aucune observation disponible pour cette variable.")

    counts = labels.value_counts()
    total = int(counts.sum())

    if modalities is not None:
        counts = counts[counts.index.isin(list(modalities))]
        if counts.empty:
            raise UnivariateError("Aucune modalité sélectionnée n'est présente dans les données.")

    if sort_by == "modalite":
        counts = counts.sort_index()

    table = pd.DataFrame({
        "Modalité": counts.index.astype(str),
        "Effectif": counts.to_numpy(dtype=int),
    })
    table["Fréquence (%)"] = (table["Effectif"] / total * 100).round(2)
    table["Effectif cumulé"] = table["Effectif"].cumsum()
    table["Fréquence cumulée (%)"] = table["Fréquence (%)"].cumsum().round(2)
    return table.reset_index(drop=True)