"""Analyse des correspondances multiples (ACM) sur plusieurs variables catégorielles.

Les variables sont transformées en tableau d'indicatrices (une colonne par modalité),
puis analysées par décomposition en valeurs singulières, comme une AFC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.acp import FactorialError

MIN_VARIABLES = 2
MIN_OBSERVATIONS = 3
MAX_MODALITIES = 30
MAX_ROWS = 100_000


def prepare_categorical(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, int]:
    """Sélectionne les variables catégorielles et retire les observations incomplètes."""
    columns = list(columns or [])
    if len(columns) < MIN_VARIABLES:
        raise FactorialError("Sélectionnez au moins deux variables catégorielles.")
    if len(set(columns)) != len(columns):
        raise FactorialError("Chaque variable ne peut être sélectionnée qu'une seule fois.")

    sub = df[columns].dropna()
    n_removed = len(df) - len(sub)
    if len(sub) < MIN_OBSERVATIONS:
        raise FactorialError(f"Au moins {MIN_OBSERVATIONS} observations complètes sont nécessaires.")
    if len(sub) > MAX_ROWS:
        raise FactorialError(
            f"Le jeu de données dépasse {MAX_ROWS:,} observations. Échantillonnez-le avant l'analyse.".replace(",", " ")
        )

    sub = sub.astype(str)
    for col in columns:
        n_mod = sub[col].nunique()
        if n_mod < 2:
            raise FactorialError(f"« {col} » ne contient qu'une modalité : elle ne peut pas être analysée.")
        if n_mod > MAX_MODALITIES:
            raise FactorialError(
                f"« {col} » a {n_mod} modalités (limite : {MAX_MODALITIES}). Regroupez-les dans la page Nettoyage."
            )
    return sub, n_removed


def build_indicator(sub: pd.DataFrame, columns) -> tuple[np.ndarray, pd.DataFrame]:
    """Tableau disjonctif complet : une colonne 0/1 par modalité de chaque variable."""
    blocks, rows = [], []
    for col in columns:
        dummies = pd.get_dummies(sub[col], dtype=float)
        blocks.append(dummies.to_numpy())
        rows.extend(
            {"Variable": col, "Modalité": m, "Libellé": f"{col} = {m}"} for m in dummies.columns
        )
    return np.hstack(blocks), pd.DataFrame(rows)


def _cos2(coords: np.ndarray) -> np.ndarray:
    sq = coords**2
    total = sq.sum(axis=1, keepdims=True)
    return np.divide(sq, total, out=np.zeros_like(sq), where=total > 0)


def run_mca(indicator: np.ndarray, info: pd.DataFrame, index) -> dict:
    """Calcule l'ACM. Les inerties sont données brutes et corrigées (méthode de Benzécri)."""
    n = indicator.shape[0]
    q = info["Variable"].nunique()

    p = indicator / indicator.sum()
    r = p.sum(axis=1)                      # chaque masse vaut 1/n
    c = p.sum(axis=0)
    expected = np.outer(r, c)

    s_mat = (p - expected) / np.sqrt(expected)
    u, sv, vt = np.linalg.svd(s_mat, full_matrices=False)
    keep = sv > 1e-10
    sv, u, v = sv[keep], u[:, keep], vt.T[:, keep]
    if len(sv) < 2:
        raise FactorialError("Les variables ne permettent pas d'obtenir au moins deux axes.")

    lam = sv**2
    axes = [f"Axe {i + 1}" for i in range(len(lam))]
    raw_pct = lam / lam.sum() * 100

    # Correction de Benzécri : seules les valeurs propres supérieures à 1/Q sont corrigées.
    threshold = 1 / q
    adjusted = np.where(lam > threshold, ((q / (q - 1)) * (lam - threshold)) ** 2, 0.0)
    benz_pct = adjusted / adjusted.sum() * 100 if adjusted.sum() > 0 else np.zeros_like(adjusted)

    ind_coords = (u * sv) / np.sqrt(r)[:, None]
    mod_coords = (v * sv) / np.sqrt(c)[:, None]
    labels = info["Libellé"].tolist()

    mod_coords_df = pd.DataFrame(mod_coords, index=pd.Index(labels, name="Libellé"), columns=axes)
    return {
        "axes": axes,
        "eigenvalues": lam,
        "raw_pct": raw_pct,
        "benzecri_pct": benz_pct,
        "ind_coords": pd.DataFrame(ind_coords, index=index, columns=axes),
        "ind_contrib": pd.DataFrame(r[:, None] * ind_coords**2 / lam * 100, index=index, columns=axes),
        "mod_coords": mod_coords_df,
        "mod_contrib": pd.DataFrame(c[:, None] * mod_coords**2 / lam * 100,
                                    index=pd.Index(labels, name="Libellé"), columns=axes),
        "mod_cos2": pd.DataFrame(_cos2(mod_coords), index=pd.Index(labels, name="Libellé"), columns=axes),
        "n": n,
        "q": q,
    }