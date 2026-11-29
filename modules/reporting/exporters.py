"""Exports : données et tableaux en CSV ou Excel, graphiques en HTML interactif ou PNG."""
from __future__ import annotations

import io
import re

import pandas as pd

INVALID_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")
MAX_SHEET_NAME = 31


def dataframe_to_csv(df: pd.DataFrame, sep: str = ",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode("utf-8-sig")


def safe_sheet_name(name: str, used: set[str]) -> str:
    """Nom de feuille valide pour Excel : 31 caractères maximum, sans caractères interdits, unique."""
    base = INVALID_SHEET_CHARS.sub(" ", str(name)).strip()[:MAX_SHEET_NAME] or "Feuille"
    candidate, counter = base, 2
    while candidate in used:
        suffix = f" ({counter})"
        candidate = base[: MAX_SHEET_NAME - len(suffix)] + suffix
        counter += 1
    used.add(candidate)
    return candidate


def tables_to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        if not sheets:
            pd.DataFrame({"Information": ["Aucune donnée à exporter."]}).to_excel(
                writer, sheet_name="Information", index=False)
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=safe_sheet_name(name, used), index=False)
    return buffer.getvalue()


def figure_to_html(fig, include_js: bool) -> str:
    """HTML interactif. Une seule figure par page doit embarquer Plotly (include_js=True)."""
    return fig.to_html(full_html=False, include_plotlyjs=True if include_js else False)


def kaleido_available() -> bool:
    try:
        import kaleido  # noqa: F401
    except ImportError:
        return False
    return True


def figure_to_png(fig) -> bytes | None:
    """Image PNG si kaleido est installé et fonctionne ; None sinon."""
    if not kaleido_available():
        return None
    try:
        return fig.to_image(format="png", scale=1.5)
    except Exception:
        return None