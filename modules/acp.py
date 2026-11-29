"""Analyse en composantes principales (ACP) sur variables numériques.

Les variables sont centrées et réduites, puis la matrice est décomposée par SVD.
Les valeurs propres, composantes, coordonnées et contributions en sont déduites.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_VARIABLES = 2
MIN_OBSERVATIONS = 3


class FactorialError(ValueError):
    """Analyse factorielle impossible, avec un message destiné à l'utilisateur."""


@dataclass
class PCAResult:
    eigenvalues: np.ndarray
    explained_pct: np.ndarray
    cumulative_pct: np.ndarray
    loadings: pd.DataFrame
    variable_cos2: pd.DataFrame
    variable_contrib: pd.DataFrame
    scores: pd.DataFrame
    individual_cos2: pd.DataFrame
    individual_contrib: pd.DataFrame
    kaiser_count: int

    @property
    def components(self) -> list[str]:
        return list(self.loadings.columns)


def prepare_numeric(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, int]:
    """Sélectionne les variables, retire les observations incomplètes et vérifie la variance."""
    columns = list(columns or [])
    if len(columns) < MIN_VARIABLES:
        raise FactorialError("Sélectionnez au moins deux variables numériques.")

    data = df[columns].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    n_before = len(data)
    data = data.dropna()
    n_removed = n_before - len(data)
    if len(data) < MIN_OBSERVATIONS:
        raise FactorialError(f"Au moins {MIN_OBSERVATIONS} observations complètes sont nécessaires.")

    stds = data.std(ddof=1)
    constant = [c for c in columns if stds[c] == 0]
    if constant:
        raise FactorialError(
            f"Variable(s) constante(s) : {', '.join(map(str, constant))}. Retirez-les de la sélection."
        )
    return data.astype(float), n_removed


def run_pca(data: pd.DataFrame) -> PCAResult:
    """Calcule l'ACP sur des données numériques complètes."""
    n, _ = data.shape
    z = ((data - data.mean()) / data.std(ddof=1)).to_numpy(dtype=float)
    _, s, vt = np.linalg.svd(z, full_matrices=False)

    eigenvalues = s**2 / (n - 1)
    components = [f"CP{i + 1}" for i in range(len(eigenvalues))]
    explained = eigenvalues / eigenvalues.sum() * 100
    cumulative = np.cumsum(explained)

    v = vt.T                                   # vecteurs propres : variables × composantes
    loadings = v * np.sqrt(eigenvalues)        # corrélations variables / composantes
    scores = z @ v                             # coordonnées des individus

    var_cos2 = loadings**2                     # chaque ligne somme à 1
    var_contrib = v**2 * 100                   # chaque colonne somme à 100

    sq = scores**2
    row_total = sq.sum(axis=1, keepdims=True)
    ind_cos2 = np.divide(sq, row_total, out=np.zeros_like(sq), where=row_total > 0)
    ind_contrib = sq / s**2 * 100              # chaque colonne somme à 100

    return PCAResult(
        eigenvalues=eigenvalues,
        explained_pct=explained,
        cumulative_pct=cumulative,
        loadings=pd.DataFrame(loadings, index=data.columns, columns=components),
        variable_cos2=pd.DataFrame(var_cos2, index=data.columns, columns=components),
        variable_contrib=pd.DataFrame(var_contrib, index=data.columns, columns=components),
        scores=pd.DataFrame(scores, index=data.index, columns=components),
        individual_cos2=pd.DataFrame(ind_cos2, index=data.index, columns=components),
        individual_contrib=pd.DataFrame(ind_contrib, index=data.index, columns=components),
        kaiser_count=int((eigenvalues > 1).sum()),
    )


def eigen_table(result: PCAResult) -> pd.DataFrame:
    return pd.DataFrame({
        "Composante": result.components,
        "Valeur propre": result.eigenvalues,
        "Variance expliquée (%)": result.explained_pct,
        "Variance cumulée (%)": result.cumulative_pct,
    })