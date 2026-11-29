"""Analyse factorielle des correspondances (AFC) entre deux variables catégorielles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from modules.acp import FactorialError

MIN_CATEGORIES = 2
MAX_CATEGORIES = 60
EXPECTED_MIN = 5
EXPECTED_WARNING_PCT = 20.0


def prepare_contingency(df: pd.DataFrame, row_col: str, col_col: str) -> pd.DataFrame:
    """Construit le tableau de contingence des effectifs croisés."""
    if row_col == col_col:
        raise FactorialError("Choisissez deux variables différentes.")
    sub = df[[row_col, col_col]].dropna()
    if sub.empty:
        raise FactorialError("Aucune observation complète pour ce couple de variables.")

    table = pd.crosstab(sub[row_col].astype(str), sub[col_col].astype(str))
    if table.shape[0] < MIN_CATEGORIES or table.shape[1] < MIN_CATEGORIES:
        raise FactorialError("Chaque variable doit avoir au moins deux modalités.")
    if max(table.shape) > MAX_CATEGORIES:
        raise FactorialError(
            f"Une variable dépasse {MAX_CATEGORIES} modalités. Regroupez les modalités rares dans la page Nettoyage."
        )
    return table


def expected_warning(table: pd.DataFrame) -> tuple[float, float]:
    """Pourcentage de cases dont l'effectif théorique est inférieur à 5, et effectif théorique minimal."""
    counts = table.to_numpy(dtype=float)
    expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / counts.sum()
    low_pct = float((expected < EXPECTED_MIN).mean() * 100)
    return low_pct, float(expected.min())


def _cos2(coords: np.ndarray) -> np.ndarray:
    sq = coords**2
    total = sq.sum(axis=1, keepdims=True)
    return np.divide(sq, total, out=np.zeros_like(sq), where=total > 0)


def run_afc(table: pd.DataFrame) -> dict:
    """Calcule l'AFC et le test du khi-deux d'indépendance."""
    counts = table.to_numpy(dtype=float)
    n = counts.sum()
    p = counts / n
    r = p.sum(axis=1)
    c = p.sum(axis=0)
    expected = np.outer(r, c)

    s_mat = (p - expected) / np.sqrt(expected)
    u, sv, vt = np.linalg.svd(s_mat, full_matrices=False)
    keep = sv > 1e-10
    sv, u, v = sv[keep], u[:, keep], vt.T[:, keep]
    if len(sv) < 2:
        raise FactorialError("Les deux variables ne permettent pas d'obtenir au moins deux axes.")

    eig = sv**2
    axes = [f"Axe {i + 1}" for i in range(len(eig))]
    row_coords = (u * sv) / np.sqrt(r)[:, None]
    col_coords = (v * sv) / np.sqrt(c)[:, None]

    chi2, p_value, dof, _ = stats.chi2_contingency(counts, correction=False)

    return {
        "n": int(n),
        "axes": axes,
        "eigenvalues": eig,
        "explained_pct": eig / eig.sum() * 100,
        "inertia": float(eig.sum()),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "row_coords": pd.DataFrame(row_coords, index=table.index, columns=axes),
        "col_coords": pd.DataFrame(col_coords, index=table.columns, columns=axes),
        "row_contrib": pd.DataFrame(r[:, None] * row_coords**2 / eig * 100, index=table.index, columns=axes),
        "col_contrib": pd.DataFrame(c[:, None] * col_coords**2 / eig * 100, index=table.columns, columns=axes),
        "row_cos2": pd.DataFrame(_cos2(row_coords), index=table.index, columns=axes),
        "col_cos2": pd.DataFrame(_cos2(col_coords), index=table.columns, columns=axes),
        "row_profiles": pd.DataFrame(p / r[:, None], index=table.index, columns=table.columns),
        "col_profiles": pd.DataFrame((p / c[None, :]).T, index=table.columns, columns=table.index),
    }