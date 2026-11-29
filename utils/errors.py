"""Erreurs présentées à l'utilisateur : message clair en français, solution si possible, aucune trace technique.

Les erreurs métier (classes définies par l'application) sont affichées telles quelles.
Les erreurs inattendues sont journalisées avec leur trace, mais l'utilisateur ne voit qu'un message générique.
"""
from __future__ import annotations

import logging

from modules.acp import FactorialError
from modules.bivariate import BivariateError
from modules.cleaning import CleaningError
from modules.formula import FormulaError
from modules.llm.analytics_tools import ToolError
from modules.llm.llm_service import LLMError
from modules.modeling_common import ModelingError
from modules.univariate import UnivariateError
from utils.validation import DataLoadError

logger = logging.getLogger(__name__)

BUSINESS_ERRORS = (
    DataLoadError, ModelingError, BivariateError, UnivariateError, CleaningError,
    FactorialError, FormulaError, ToolError, LLMError,
)

BUSINESS_HINTS = {
    DataLoadError: "Vérifiez le format du fichier, le séparateur (« ; » ou « , ») et l'encodage (UTF-8).",
    ModelingError: "Ajustez les variables ou les paramètres, puis relancez le calcul.",
    BivariateError: "Vérifiez les types des variables dans la page Nettoyage et préparation.",
    UnivariateError: "Choisissez une variable contenant des valeurs valides.",
    CleaningError: "Vérifiez les paramètres de l'opération dans la page Nettoyage et préparation.",
    FactorialError: "Sélectionnez des variables de types compatibles, sans constantes.",
    FormulaError: "Corrigez la formule : seuls les noms de variables, les nombres, + - * / **, les parenthèses et les fonctions autorisées sont acceptés.",
    ToolError: "Reformulez la question en nommant une variable existante.",
    LLMError: "Vérifiez la configuration du mode de réponse dans l'Assistant IA, ou utilisez le mode hors-ligne.",
}

GENERIC_MESSAGE = "Une erreur inattendue s'est produite pendant l'opération."
GENERIC_HINT = "Réessayez avec d'autres paramètres. Le détail technique est enregistré dans logs/application.log."


def describe(exc: BaseException) -> tuple[str, str]:
    """Retourne (message, solution) destinés à l'utilisateur. Ne contient jamais de trace."""
    if isinstance(exc, BUSINESS_ERRORS):
        hint = next((text for cls, text in BUSINESS_HINTS.items() if isinstance(exc, cls)), "")
        return str(exc), hint
    if isinstance(exc, MemoryError):
        return "Mémoire insuffisante pour ce calcul.", "Réduisez le nombre de lignes ou de variables, ou échantillonnez les données."
    if isinstance(exc, ModuleNotFoundError):
        name = exc.name or "une bibliothèque"
        return (
            f"La dépendance facultative « {name} » n'est pas installée.",
            f"Installez-la dans le terminal avec .venv\\Scripts\\python.exe -m pip install {name}, puis relancez l'application.",
        )
    if isinstance(exc, UnicodeDecodeError):
        return "L'encodage du fichier n'est pas reconnu.", "Enregistrez le fichier en UTF-8, puis réessayez."
    if isinstance(exc, TimeoutError):
        return "Le délai d'attente est dépassé.", "Réduisez la taille des données ou le nombre de modèles comparés."
    return GENERIC_MESSAGE, GENERIC_HINT


def report(exc: BaseException, context: str = "") -> None:
    """Affiche l'erreur dans l'interface et la journalise. Import Streamlit tardif : le module reste testable."""
    import streamlit as st

    message, hint = describe(exc)
    if isinstance(exc, BUSINESS_ERRORS):
        logger.info("Erreur métier (%s) : %s", context, type(exc).__name__)
    else:
        logger.exception("Erreur inattendue (%s)", context)
    st.error(message)
    if hint:
        st.info(f"Solution : {hint}")