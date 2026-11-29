"""Construction du contexte transmis au LLM : résumés calculés, bornes de taille, données marquées comme données."""
from __future__ import annotations

import json
import unicodedata

from modules.llm import analytics_tools as at

MAX_CONTEXT_CHARS = 6000
TRUNCATION_MARK = "\n[contexte tronqué : seules les informations les plus importantes sont conservées]"


def sanitize(text, max_len: int = 120) -> str:
    """Supprime les caractères de contrôle (retours à la ligne, tabulations) et limite la longueur."""
    cleaned = "".join(ch for ch in str(text) if unicodedata.category(ch) != "Cc")
    return " ".join(cleaned.split())[:max_len]


def sanitize_values(obj):
    if isinstance(obj, dict):
        return {sanitize(k, 80): sanitize_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_values(v) for v in obj]
    if isinstance(obj, str):
        return sanitize(obj, 200)
    return obj


def wrap_data(label: str, content: str) -> str:
    return f'<donnees_analytiques source="{sanitize(label, 60)}">\n{content}\n</donnees_analytiques>'


def format_result(result) -> str:
    return json.dumps(sanitize_values(result), ensure_ascii=False, indent=1)


def truncate(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - len(TRUNCATION_MARK)] + TRUNCATION_MARK


def dataset_summary(df, types) -> dict:
    """Résumé court et déterministe : dimensions et cinq variables les plus incomplètes."""
    return {
        "aperçu": at.dataset_overview(df, types),
        "valeurs_manquantes_principales": at.missing_summary(df, types, top=5)["variables"],
    }


def build_context(*, page: str, tool_name: str | None, tool_result, passages: list[dict],
                  summary: dict | None, has_data: bool = True) -> str:
    parts = []
    if not has_data:
        parts.append("Aucun jeu de données n'est chargé dans l'application.")
    if summary:
        parts.append(wrap_data("résumé du jeu de données", format_result(summary)))
    if tool_result is not None:
        parts.append(wrap_data(f"outil {sanitize(tool_name or '', 40)}", format_result(tool_result)))
    if passages:
        lines = [f"[{p['id']}] {p['term']} (source : {p['source']}) : {p['simple']}" for p in passages]
        parts.append("Documentation pertinente :\n" + "\n".join(lines))
    parts.append(f"Page consultée : {sanitize(page, 60)}")
    return truncate("\n\n".join(parts))