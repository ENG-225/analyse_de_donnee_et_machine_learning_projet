"""Contrôles appliqués au jeu de données après lecture, avant tout calcul.

Objectif : protéger la mémoire, signaler les erreurs de format courantes et prévenir les calculs longs.
"""
from __future__ import annotations

import pandas as pd

from utils.validation import DataLoadError

MAX_COLUMNS = 500
MAX_CELLS = 50_000_000
WARN_ROWS = 300_000
SEPARATOR_CHARS = (";", "\t", "|")


def check_dataframe(df: pd.DataFrame) -> list[str]:
    """Bloque les jeux trop grands. Retourne les avertissements à afficher, sans bloquer."""
    if df.shape[1] > MAX_COLUMNS:
        raise DataLoadError(
            f"Le fichier contient {df.shape[1]} colonnes (limite : {MAX_COLUMNS}). "
            "Retirez les colonnes inutiles avant l'importation."
        )
    cells = df.shape[0] * df.shape[1]
    if cells > MAX_CELLS:
        raise DataLoadError(
            f"Le fichier contient {cells:,} cellules (limite : {MAX_CELLS:,}). "
            "Échantillonnez les données avant l'importation.".replace(",", " ")
        )

    warnings = []
    if df.shape[0] > WARN_ROWS:
        warnings.append(
            f"Grand jeu de données ({df.shape[0]} lignes) : l'ACM, le Deep Learning et la comparaison globale "
            "peuvent être longs."
        )
    empty = [str(c) for c in df.columns if df[c].isna().all()]
    if empty:
        warnings.append(f"Colonnes sans aucune donnée : {', '.join(empty)}. Elles seront ignorées par les analyses.")
    if df.shape[1] == 1 and any(sep in str(df.columns[0]) for sep in SEPARATOR_CHARS):
        warnings.append(
            "Une seule colonne détectée, dont le nom contient un séparateur : le séparateur du fichier est "
            "probablement incorrect (« ; » ou « , »)."
        )
    return warnings