"""Orchestration de l'assistant : routage déterministe vers les outils, RAG documentaire, appel du LLM."""
from __future__ import annotations

import re

from modules.llm import analytics_tools as at
from modules.llm import context_builder as cb
from modules.llm import knowledge_base as kb
from modules.llm import prompts
from modules.llm.conversation import MAX_HISTORY_MESSAGES
from modules.llm.llm_service import LLMError, LLMService
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC

INTENT_PATTERNS = [
    ("dataset_overview", r"(combien|nombre|dimension|taille).*(lignes|observations|colonnes|variables)|taille du (jeu|fichier)"),
    ("variable_types", r"types? des variables|quelles? (sont )?les variables|liste des variables|variables disponibles"),
    ("missing_summary", r"manquant"),
    ("outliers", r"aberrant|extreme|outlier"),
    ("correlations", r"correl"),
    ("most_dispersed", r"dispers|plus variable|variabilite"),
    ("class_balance", r"desequilibr|equilibre|repartition des (classes|modalites|categories)"),
    ("contingency", r"contingence|croise|lien entre|association entre"),
    ("model_results", r"mes modeles|meilleur modele|metrique|rmse|mae|roc|performances?|comparaison des modeles|resultats? du modele"),
    ("describe_variable", r"moyenne|mediane|ecart|distribution|quartile|asymetrie|aplatissement"),
]


def normalize(text: str) -> str:
    return kb.normalize(text)


def mentioned_variables(question: str, columns) -> list[str]:
    query = normalize(question)
    found = []
    for col in sorted(columns, key=lambda c: len(str(c)), reverse=True):
        name = normalize(col)
        if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query):
            found.append(col)
    return found


def available_source(extras: dict | None) -> str | None:
    for source, key in at.RESULT_KEYS.items():
        if (extras or {}).get(key):
            return source
    return None


def route(question: str, df, types, extras: dict | None) -> tuple[str | None, dict]:
    """Choisit l'outil à appeler. Retourne (None, {}) si la question ne porte pas sur les données."""
    if df is None:
        return None, {}
    query = normalize(question)
    mentions = mentioned_variables(question, list(df.columns))
    numeric = [v for v in mentions if types[v] == NUMERIC]
    categorical = [v for v in mentions if types[v] in (CATEGORICAL, BOOLEAN)]

    for intent, pattern in INTENT_PATTERNS:
        if not re.search(pattern, query):
            continue
        if intent == "describe_variable":
            return ("describe_variable", {"variable": numeric[0]}) if numeric else (None, {})
        if intent == "contingency":
            return ("contingency", {"variable_a": categorical[0], "variable_b": categorical[1]}) \
                if len(categorical) >= 2 else (None, {})
        if intent == "class_balance":
            return ("class_balance", {"variable": categorical[0]}) if categorical else (None, {})
        if intent == "model_results":
            source = available_source(extras)
            return ("model_results", {"source": source or "gcmp"})
        return intent, {}
    return None, {}


def answer_question(question: str, *, df, types, service: LLMService, history: list[dict],
                    category: str | None, extras: dict | None = None, page: str = "Assistant IA") -> dict:
    """Répond à une question. Le LLM n'est appelé que si le contexte est prêt et sans erreur d'outil."""
    tool_name, kwargs = route(question, df, types, extras)
    tool_result = None
    if tool_name:
        try:
            tool_result = at.run_tool(tool_name, df, types, extras=extras, **kwargs)
        except at.ToolError as exc:
            return {"text": f"Je ne peux pas répondre à partir des données : {exc}", "sources": [],
                    "tool": tool_name, "used_llm": False, "verified": service.verified}

    passages = kb.search(question, k=3)
    summary = cb.dataset_summary(df, types) if df is not None else None
    context = cb.build_context(
        page=page, tool_name=tool_name, tool_result=tool_result, passages=passages,
        summary=summary, has_data=df is not None,
    )
    messages = [{"role": "system", "content": prompts.build_system_prompt(category)}]
    messages += history[-MAX_HISTORY_MESSAGES:]
    messages.append({
        "role": "user",
        "content": f"{context}\n\nQuestion de l'utilisateur : {cb.sanitize(question, 1000)}",
    })
    try:
        text = service.send(messages)
    except LLMError as exc:
        return {"text": f"Assistant indisponible : {exc}", "sources": [], "tool": tool_name,
                "used_llm": False, "verified": service.verified}
    return {
        "text": text,
        "sources": [{"id": p["id"], "term": p["term"], "source": p["source"]} for p in passages],
        "tool": tool_name,
        "used_llm": True,
        "verified": service.verified,
    }

def _fmt_value(value) -> str:
    if value is None:
        return "non disponible"
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_tool_result(value, depth: int = 0) -> str:
    """Affiche un résultat d'outil en liste Markdown lisible, sans passer par un LLM."""
    pad = "  " * depth
    lines = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}- **{key}** :")
                lines.append(format_tool_result(item, depth + 1))
            else:
                lines.append(f"{pad}- **{key}** : {_fmt_value(item)}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                parts = [f"{k} : {_fmt_value(v)}" for k, v in item.items() if not isinstance(v, (dict, list))]
                lines.append(f"{pad}- " + " · ".join(parts))
            else:
                lines.append(f"{pad}- {_fmt_value(item)}")
    else:
        lines.append(f"{pad}- {_fmt_value(value)}")
    return "\n".join(line for line in lines if line.strip())


def answer_without_llm(question: str, *, df, types, extras: dict | None = None,
                       category: str | None = None) -> dict:
    """Réponse sans modèle de langage : calcul exact et définitions de la base documentaire."""
    tool_name, kwargs = route(question, df, types, extras)
    passages = kb.search(question, k=3)
    sections = []

    if tool_name:
        try:
            result = at.run_tool(tool_name, df, types, extras=extras, **kwargs)
            sections.append(
                "Résultat calculé directement par l'application (aucun modèle de langage utilisé) :\n\n"
                + format_tool_result(result)
            )
        except at.ToolError as exc:
            sections.append(f"Je ne peux pas répondre à partir des données : {exc}")

    for p in passages:
        block = f"**{p['term']}** : {p['simple']}\n\n*Exemple* : {p['example']}"
        if p.get("formula"):
            block += f"\n\n*Formule* : `{p['formula']}`"
        if p.get("errors"):
            block += f"\n\n*Erreur à éviter* : {p['errors'][0]}"
        block += f"\n\n*Source* : {p['source']}"
        sections.append(block)

    if not sections:
        sections.append(
            "Je n'ai pas reconnu de question sur vos données ni de notion de la base documentaire. "
            "Essayez par exemple : « Combien de lignes contient mon jeu de données ? », "
            "« Quelles variables sont corrélées ? » ou « C'est quoi une p-value ? »."
        )

    return {
        "text": "\n\n---\n\n".join(sections),
        "sources": [{"id": p["id"], "term": p["term"], "source": p["source"]} for p in passages],
        "tool": tool_name,
        "used_llm": False,
        "verified": False,
    }