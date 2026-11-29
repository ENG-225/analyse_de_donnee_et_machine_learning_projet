"""Analyse bivariée : relation entre deux variables, adaptée au type de chacune.

- numérique × numérique : corrélations, régression linéaire, LOWESS, observations atypiques ;
- numérique × catégorielle : statistiques par groupe, ANOVA, Kruskal-Wallis, post-hoc ;
- catégorielle × catégorielle : contingence, khi-deux, Fisher ou permutations, V de Cramér.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from modules.profiling import BOOLEAN, CATEGORICAL, DATE, NUMERIC, TEXT, outlier_mask

ALPHA = 0.05
MIN_PAIRS = 3
MIN_GROUP_SIZE = 3
RECOMMENDED_GROUP_SIZE = 5
MAX_GROUPS = 30
MAX_CATEGORIES = 50
EXPECTED_MIN = 5
SHAPIRO_MAX = 5000
LOESS_MIN_POINTS = 10
LOESS_FRAC = 0.6
PERMUTATIONS = 2000
SEED = 42
STUDENTIZED_LIMIT = 3.0

NUM_NUM = "numerique_numerique"
CAT_CAT = "categorielle_categorielle"
MIXED = "mixte"


class BivariateError(ValueError):
    """Analyse bivariée impossible, avec un message destiné à l'utilisateur."""


# ----- Détection du type -----

def _kind(types: pd.Series, column: str) -> str:
    kind = types[column]
    if kind == NUMERIC:
        return "numerique"
    if kind in (CATEGORICAL, BOOLEAN):
        return "categorielle"
    if kind == TEXT:
        raise BivariateError(
            f"« {column} » est un texte libre. Convertissez-la en catégorielle dans la page Nettoyage."
        )
    if kind == DATE:
        raise BivariateError(
            f"« {column} » est une date : les dates ne sont pas prises en charge dans l'analyse bivariée."
        )
    raise BivariateError(f"« {column} » n'est pas exploitable dans l'analyse bivariée.")


def pair_kind(types: pd.Series, x: str, y: str) -> str:
    if x == y:
        raise BivariateError("Choisissez deux variables différentes.")
    kx, ky = _kind(types, x), _kind(types, y)
    if kx == ky == "numerique":
        return NUM_NUM
    if kx == ky == "categorielle":
        return CAT_CAT
    return MIXED


def split_mixed(types: pd.Series, x: str, y: str) -> tuple[str, str]:
    """Retourne (variable numérique, variable catégorielle) pour une paire mixte."""
    return (x, y) if _kind(types, x) == "numerique" else (y, x)


# ----- Libellés d'interprétation -----

def interpret_strength(value: float) -> str:
    if value is None or np.isnan(value):
        return "non calculable"
    a = abs(value)
    if a < 0.1:
        return "négligeable"
    if a < 0.3:
        return "faible"
    if a < 0.5:
        return "modérée"
    if a < 0.7:
        return "forte"
    return "très forte"


def interpret_direction(value: float) -> str:
    if value is None or np.isnan(value) or value == 0:
        return "sans direction nette"
    if value > 0:
        return "positive (les deux variables évoluent dans le même sens)"
    return "négative (les variables évoluent en sens opposé)"


def interpret_cramer(value: float) -> str:
    if value is None or np.isnan(value):
        return "non calculable"
    if value < 0.1:
        return "négligeable"
    if value < 0.3:
        return "faible"
    if value < 0.5:
        return "modérée"
    return "forte"


# ----- Numérique × numérique -----

def clean_numeric_pair(df: pd.DataFrame, x: str, y: str) -> tuple[pd.DataFrame, dict]:
    sub = pd.DataFrame({
        x: pd.to_numeric(df[x], errors="coerce"),
        y: pd.to_numeric(df[y], errors="coerce"),
    }, index=df.index)
    complete = sub.dropna()
    info = {
        "total": len(df),
        "manquantes_x": int(sub[x].isna().sum()),
        "manquantes_y": int(sub[y].isna().sum()),
        "utilisees": len(complete),
        "exclues": len(df) - len(complete),
    }
    if len(complete) < MIN_PAIRS:
        raise BivariateError(f"Au moins {MIN_PAIRS} paires d'observations complètes sont nécessaires.")
    if complete[x].nunique() < 2 or complete[y].nunique() < 2:
        raise BivariateError(
            "Une des deux variables est constante sur les observations complètes : la corrélation n'est pas définie."
        )
    return complete, info


def pearson_test(x: np.ndarray, y: np.ndarray) -> dict:
    n = len(x)
    r, p = stats.pearsonr(x, y)
    r = float(r)
    t_stat = np.inf if abs(r) >= 1 else r * np.sqrt((n - 2) / (1 - r**2))
    if n > 3 and abs(r) < 1:
        z = np.arctanh(r)
        se = 1 / np.sqrt(n - 3)
        crit = stats.norm.ppf(0.975)
        ci_low, ci_high = float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))
    else:
        ci_low, ci_high = float("nan"), float("nan")
    return {"r": r, "p": float(p), "t": float(t_stat), "ddl": n - 2, "ic_bas": ci_low, "ic_haut": ci_high}


def spearman_test(x: np.ndarray, y: np.ndarray) -> dict:
    rho, p = stats.spearmanr(x, y)
    return {"rho": float(rho), "p": float(p)}


def linear_regression(x: np.ndarray, y: np.ndarray) -> dict:
    design = sm.add_constant(np.asarray(x, dtype=float))
    model = sm.OLS(np.asarray(y, dtype=float), design).fit()
    influence = model.get_influence()
    conf = model.conf_int()
    return {
        "intercept": float(model.params[0]),
        "pente": float(model.params[1]),
        "r2": float(model.rsquared),
        "p_pente": float(model.pvalues[1]),
        "ic_pente": (float(conf[1, 0]), float(conf[1, 1])),
        "residus_studentises": np.asarray(influence.resid_studentized_external),
        "levier": np.asarray(influence.hat_matrix_diag),
    }


def atypical_mask(complete: pd.DataFrame, x: str, y: str, regression: dict) -> pd.Series:
    """Observation atypique : hors bornes de Tukey sur X ou Y, résidu studentisé élevé ou levier fort."""
    tukey = outlier_mask(complete[x]) | outlier_mask(complete[y])
    stud = pd.Series(np.abs(regression["residus_studentises"]) > STUDENTIZED_LIMIT, index=complete.index)
    n = len(complete)
    leverage = pd.Series(regression["levier"] > 2 * 2 / n, index=complete.index)
    return (tukey | stud | leverage).astype(bool)


def loess_curve(x: np.ndarray, y: np.ndarray):
    """Courbe LOWESS (version robuste du LOESS), ou None si elle n'est pas calculable."""
    if len(x) < LOESS_MIN_POINTS:
        return None
    try:
        return lowess(np.asarray(y, float), np.asarray(x, float), frac=LOESS_FRAC, return_sorted=True)
    except Exception:
        return None


def correlation_matrices(df: pd.DataFrame, columns, method: str = "pearson") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrice des coefficients et matrice des p-values pour chaque paire de variables."""
    if len(columns) < 2:
        raise BivariateError("Sélectionnez au moins deux variables numériques.")
    data = df[list(columns)].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    corr = data.corr(method=method)

    pvals = pd.DataFrame(np.nan, index=list(columns), columns=list(columns))
    test = stats.pearsonr if method == "pearson" else stats.spearmanr
    for a, b in itertools.combinations(columns, 2):
        pair = data[[a, b]].dropna()
        if len(pair) >= MIN_PAIRS and pair[a].nunique() > 1 and pair[b].nunique() > 1:
            p = float(test(pair[a], pair[b])[1])
            pvals.loc[a, b] = p
            pvals.loc[b, a] = p
    return corr, pvals


# ----- Numérique × catégorielle -----

def prepare_groups(df: pd.DataFrame, numeric: str, categorical: str):
    values = pd.to_numeric(df[numeric], errors="coerce")
    groups = df[categorical]
    mask = values.notna() & groups.notna()
    sub = pd.DataFrame({"valeur": values[mask].astype(float), "groupe": groups[mask].astype(str)})
    n_missing = len(df) - int(mask.sum())

    counts = sub["groupe"].value_counts()
    kept = counts[counts >= MIN_GROUP_SIZE].index.tolist()
    excluded = counts[counts < MIN_GROUP_SIZE].index.tolist()
    if len(kept) < 2:
        raise BivariateError(
            f"Au moins deux groupes de {MIN_GROUP_SIZE} observations ou plus sont nécessaires pour comparer les groupes."
        )
    if len(kept) > MAX_GROUPS:
        raise BivariateError(
            f"La variable catégorielle a {len(kept)} groupes (limite : {MAX_GROUPS}). Regroupez les modalités d'abord."
        )
    sub = sub[sub["groupe"].isin(kept)].reset_index(drop=True)
    return sub, excluded, n_missing


def group_descriptives(sub: pd.DataFrame) -> pd.DataFrame:
    grouped = sub.groupby("groupe")["valeur"]
    table = pd.DataFrame({
        "Effectif": grouped.size(),
        "Moyenne": grouped.mean(),
        "Écart-type": grouped.std(ddof=1),
        "Médiane": grouped.median(),
        "Q1": grouped.quantile(0.25),
        "Q3": grouped.quantile(0.75),
        "Minimum": grouped.min(),
        "Maximum": grouped.max(),
    })
    return table.reset_index().rename(columns={"groupe": "Groupe"})


def check_assumptions(sub: pd.DataFrame) -> dict:
    groups = {name: g["valeur"].to_numpy(dtype=float) for name, g in sub.groupby("groupe")}
    small = [name for name, v in groups.items() if len(v) < RECOMMENDED_GROUP_SIZE]

    normality = {}
    for name, v in groups.items():
        if 3 <= len(v) <= SHAPIRO_MAX and np.unique(v).size > 1:
            normality[name] = float(stats.shapiro(v).pvalue)
        else:
            normality[name] = None
    tested = [p for p in normality.values() if p is not None]
    normality_ok = all(p >= ALPHA for p in tested) if tested else None

    arrays = list(groups.values())
    levene_p = None
    if all(np.unique(a).size > 1 for a in arrays):
        try:
            levene_p = float(stats.levene(*arrays).pvalue)
        except ValueError:
            levene_p = None
    homogeneity_ok = (levene_p >= ALPHA) if levene_p is not None else None

    return {
        "petits_groupes": small,
        "normalite": normality,
        "normalite_ok": normality_ok,
        "levene_p": levene_p,
        "homogeneite_ok": homogeneity_ok,
    }


def group_tests(sub: pd.DataFrame) -> dict:
    groups = [g["valeur"].to_numpy(dtype=float) for _, g in sub.groupby("groupe")]
    k = len(groups)
    n = sum(len(g) for g in groups)

    grand_mean = float(sub["valeur"].mean())
    ss_between = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups))
    ss_total = float(((sub["valeur"] - grand_mean) ** 2).sum())
    eta2 = ss_between / ss_total if ss_total > 0 else float("nan")

    f_stat, f_p = stats.f_oneway(*groups)
    h_stat, h_p = stats.kruskal(*groups)
    eta2_h = max(0.0, (h_stat - k + 1) / (n - k)) if n > k else float("nan")

    results = {
        "anova": {
            "nom": "ANOVA à un facteur", "nom_statistique": "F", "statistique": float(f_stat),
            "ddl": f"{k - 1} ; {n - k}", "p": float(f_p), "taille_effet": eta2, "nom_effet": "η²",
        },
        "kruskal": {
            "nom": "Kruskal-Wallis", "nom_statistique": "H", "statistique": float(h_stat),
            "ddl": k - 1, "p": float(h_p), "taille_effet": eta2_h, "nom_effet": "η²_H",
        },
    }
    if k == 2:
        t_stat, t_p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
        results["welch"] = {
            "nom": "Test t de Welch", "nom_statistique": "t", "statistique": float(t_stat),
            "ddl": "—", "p": float(t_p), "taille_effet": None, "nom_effet": "—",
        }
    return results


def recommend_test(assumptions: dict, k: int) -> str:
    """Test recommandé : paramétrique si la normalité et l'égalité des variances sont acceptées."""
    parametric_ok = assumptions["normalite_ok"] is True and assumptions["homogeneite_ok"] is True
    if parametric_ok:
        return "welch" if k == 2 else "anova"
    return "kruskal"


def posthoc_tukey(sub: pd.DataFrame) -> pd.DataFrame:
    result = pairwise_tukeyhsd(
        endog=sub["valeur"].to_numpy(dtype=float),
        groups=sub["groupe"].to_numpy(),
        alpha=ALPHA,
    )
    data = result.summary().data
    table = pd.DataFrame(data[1:], columns=data[0])
    return table.rename(columns={
        "group1": "Groupe 1",
        "group2": "Groupe 2",
        "meandiff": "Différence des moyennes",
        "p-adj": "p-value ajustée (Tukey)",
        "lower": "IC inférieur",
        "upper": "IC supérieur",
        "reject": "Différence significative",
    })


def posthoc_mannwhitney(sub: pd.DataFrame) -> pd.DataFrame:
    groups = {name: g["valeur"].to_numpy(dtype=float) for name, g in sub.groupby("groupe")}
    pairs = list(itertools.combinations(groups, 2))
    m = len(pairs)
    rows = []
    for a, b in pairs:
        p = float(stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue)
        rows.append({
            "Groupe 1": a,
            "Groupe 2": b,
            "p-value brute": p,
            "p-value corrigée (Bonferroni)": min(1.0, p * m),
        })
    return pd.DataFrame(rows)


# ----- Catégorielle × catégorielle -----

def prepare_contingency(df: pd.DataFrame, x: str, y: str) -> tuple[pd.DataFrame, int]:
    sub = df[[x, y]].dropna()
    n_missing = len(df) - len(sub)
    if sub.empty:
        raise BivariateError("Aucune observation complète pour ce couple de variables.")
    table = pd.crosstab(sub[x].astype(str), sub[y].astype(str))
    if min(table.shape) < 2:
        raise BivariateError("Chaque variable doit avoir au moins deux modalités.")
    if max(table.shape) > MAX_CATEGORIES:
        raise BivariateError(
            f"Une variable dépasse {MAX_CATEGORIES} modalités. Regroupez les modalités rares dans la page Nettoyage."
        )
    return table, n_missing


def frequency_tables(table: pd.DataFrame) -> dict:
    n = table.to_numpy(dtype=float).sum()
    return {
        "absolues": table,
        "pct_total": table / n * 100,
        "pct_ligne": table.div(table.sum(axis=1), axis=0) * 100,
        "pct_colonne": table.div(table.sum(axis=0), axis=1) * 100,
    }


def chi2_analysis(table: pd.DataFrame) -> dict:
    obs = table.to_numpy(dtype=float)
    chi2, p, dof, expected = stats.chi2_contingency(obs, correction=False)
    n = obs.sum()
    k = min(obs.shape) - 1
    cramer = float(np.sqrt(chi2 / (n * k))) if k > 0 and n > 0 else float("nan")
    residuals = (obs - expected) / np.sqrt(expected)
    return {
        "chi2": float(chi2),
        "ddl": int(dof),
        "p": float(p),
        "V": cramer,
        "cases_faibles_pct": float((expected < EXPECTED_MIN).mean() * 100),
        "effectif_theorique_min": float(expected.min()),
        "attendu": pd.DataFrame(expected, index=table.index, columns=table.columns),
        "residus": pd.DataFrame(residuals, index=table.index, columns=table.columns),
    }


def chi2_is_reliable(chi: dict) -> bool:
    """Règle usuelle : au plus 20 % des cases avec un effectif théorique inférieur à 5, et aucun inférieur à 1."""
    return chi["cases_faibles_pct"] <= 20 and chi["effectif_theorique_min"] >= 1


def exact_test(table: pd.DataFrame) -> dict:
    obs = table.to_numpy(dtype=int)
    if obs.shape == (2, 2):
        odds, p = stats.fisher_exact(obs)
        return {
            "methode": "Test exact de Fisher (tableau 2 × 2)",
            "nom_statistique": "Odds ratio",
            "statistique": float(odds),
            "p": float(p),
        }

    n_rows, n_cols = obs.shape
    counts = obs.ravel()
    cell_i = np.repeat(np.arange(n_rows), n_cols)
    cell_j = np.tile(np.arange(n_cols), n_rows)
    xs = np.repeat(cell_i, counts)
    ys = np.repeat(cell_j, counts)
    total = len(xs)

    def chi2_of(y_values: np.ndarray) -> float:
        m = np.bincount(xs * n_cols + y_values, minlength=n_rows * n_cols).reshape(n_rows, n_cols).astype(float)
        e = np.outer(m.sum(axis=1), m.sum(axis=0)) / total
        mask = e > 0
        return float(np.sum((m[mask] - e[mask]) ** 2 / e[mask]))

    observed = chi2_of(ys)
    rng = np.random.default_rng(SEED)
    shuffled = ys.copy()
    extreme = 0
    for _ in range(PERMUTATIONS):
        rng.shuffle(shuffled)
        if chi2_of(shuffled) >= observed - 1e-12:
            extreme += 1
    p = (extreme + 1) / (PERMUTATIONS + 1)
    return {
        "methode": f"Test par permutation ({PERMUTATIONS} permutations, approximation Monte Carlo du test exact)",
        "nom_statistique": "Khi-deux",
        "statistique": observed,
        "p": float(p),
    }