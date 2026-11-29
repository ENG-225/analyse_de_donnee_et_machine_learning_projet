"""Validation des fichiers importés et exceptions métier."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MAX_FILE_SIZE_MB = 200
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".sas7bdat", ".json", ".parquet"}


class DataLoadError(Exception):
    """Erreur de chargement dont le message est destiné à l'utilisateur."""


def validate_file(filename: str, size_bytes: int) -> None:
    """Vérifie l'extension et la taille du fichier avant lecture."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        formats = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DataLoadError(
            f"Format « {extension or 'inconnu'} » non pris en charge. Formats acceptés : {formats}."
        )
    if size_bytes == 0:
        raise DataLoadError("Le fichier est vide.")
    if size_bytes > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DataLoadError(f"Le fichier dépasse la taille maximale de {MAX_FILE_SIZE_MB} Mo.")


def validate_dataframe(df: pd.DataFrame) -> None:
    """Vérifie que le jeu de données chargé contient des données exploitables."""
    if df.shape[1] == 0:
        raise DataLoadError("Aucune colonne n'a été détectée. Vérifiez le séparateur ou le format du fichier.")
    if df.shape[0] == 0:
        raise DataLoadError("Le fichier ne contient aucune observation (seulement un en-tête).")