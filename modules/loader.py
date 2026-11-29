"""Chargement des fichiers de données.

Formats pris en charge : CSV (séparateur détecté automatiquement), Excel (.xlsx, .xls),
SAS (.sas7bdat), JSON et Parquet.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import tempfile
from pathlib import Path

import pandas as pd
import pyreadstat

from utils.validation import DataLoadError, validate_dataframe, validate_file

logger = logging.getLogger(__name__)

CANDIDATE_SEPARATORS = (",", ";", "\t", "|", ":")
CANDIDATE_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
NESTED_TYPES = (list, dict, set, tuple)


def decode_text(raw: bytes) -> str:
    """Décode un contenu texte en essayant plusieurs encodages courants."""
    for encoding in CANDIDATE_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataLoadError("Encodage non reconnu. Enregistrez le fichier en UTF-8 puis réessayez.")


def detect_separator(text: str) -> str:
    """Détecte le séparateur d'un fichier CSV à partir de ses premières lignes."""
    lines = text.splitlines()[:50]
    if not lines:
        return ","
    sample = "\n".join(lines)
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_SEPARATORS)).delimiter
    except csv.Error:
        counts = {sep: lines[0].count(sep) for sep in CANDIDATE_SEPARATORS}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _excel_engine(suffix: str) -> str:
    return "xlrd" if suffix == ".xls" else "openpyxl"


def list_excel_sheets(raw: bytes, filename: str) -> list[str]:
    """Retourne la liste des feuilles d'un classeur Excel."""
    suffix = Path(filename).suffix.lower()
    with pd.ExcelFile(io.BytesIO(raw), engine=_excel_engine(suffix)) as workbook:
        return list(workbook.sheet_names)


def _read_csv(raw: bytes, suffix: str, sheet_name: str | None) -> pd.DataFrame:
    text = decode_text(raw)
    separator = detect_separator(text)
    logger.info("Séparateur détecté : %r", separator)
    return pd.read_csv(io.StringIO(text), sep=separator)


def _read_excel(raw: bytes, suffix: str, sheet_name: str | None) -> pd.DataFrame:
    return pd.read_excel(
        io.BytesIO(raw),
        sheet_name=sheet_name if sheet_name is not None else 0,
        engine=_excel_engine(suffix),
    )


def _read_sas(raw: bytes, suffix: str, sheet_name: str | None) -> pd.DataFrame:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".sas7bdat", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        df, _meta = pyreadstat.read_sas7bdat(tmp_path)
        return df
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _read_json(raw: bytes, suffix: str, sheet_name: str | None) -> pd.DataFrame:
    text = decode_text(raw)
    try:
        return pd.read_json(io.StringIO(text))
    except ValueError:
        return pd.read_json(io.StringIO(text), lines=True)


def _read_parquet(raw: bytes, suffix: str, sheet_name: str | None) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(raw))


READERS = {
    ".csv": _read_csv,
    ".xlsx": _read_excel,
    ".xls": _read_excel,
    ".sas7bdat": _read_sas,
    ".json": _read_json,
    ".parquet": _read_parquet,
}


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les noms de colonnes et convertit les valeurs imbriquées en texte."""
    final_names: list[str] = []
    used: set[str] = set()
    for raw_name in df.columns:
        base = str(raw_name).strip() or "colonne_sans_nom"
        name, counter = base, 2
        while name in used:
            name = f"{base}_{counter}"
            counter += 1
        used.add(name)
        final_names.append(name)
    df.columns = final_names

    for col in df.select_dtypes(include="object").columns:
        if df[col].map(lambda v: isinstance(v, NESTED_TYPES)).any():
            df[col] = df[col].map(lambda v: str(v) if isinstance(v, NESTED_TYPES) else v)
    return df


def load_dataset(raw: bytes, filename: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Charge un fichier de données et retourne un DataFrame validé.

    Lève DataLoadError avec un message en français si le fichier ne peut pas être lu.
    """
    validate_file(filename, len(raw))
    suffix = Path(filename).suffix.lower()
    reader = READERS[suffix]
    try:
        df = reader(raw, suffix, sheet_name)
    except DataLoadError:
        raise
    except Exception as exc:
        logger.exception("Échec du chargement de %s", filename)
        raise DataLoadError(
            f"Impossible de lire le fichier « {filename} ». Vérifiez son format et son contenu."
        ) from exc

    df = _normalize_dataframe(df)
    validate_dataframe(df)
    return df