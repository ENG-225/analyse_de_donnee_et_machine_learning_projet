"""Gestion de st.session_state : données importées, version de travail et historique.

Règle : les données ne sont jamais modifiées en place. Chaque transformation crée un
nouveau DataFrame et conserve l'état précédent, ce qui permet d'annuler une étape.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

_ORIGINAL_KEY = "donnees_originales"
_WORKING_KEY = "donnees_travail"
_NAME_KEY = "nom_fichier"
_HISTORY_KEY = "historique_transformations"
MAX_HISTORY = 20


def init_state() -> None:
    """Initialise les clés de session utilisées par l'application."""
    for key in (_ORIGINAL_KEY, _WORKING_KEY, _NAME_KEY):
        st.session_state.setdefault(key, None)
    st.session_state.setdefault(_HISTORY_KEY, [])


def set_dataset(df: pd.DataFrame, name: str) -> None:
    """Enregistre un nouveau jeu de données comme original et version de travail."""
    st.session_state[_ORIGINAL_KEY] = df
    st.session_state[_WORKING_KEY] = df
    st.session_state[_NAME_KEY] = name
    st.session_state[_HISTORY_KEY] = []


def has_dataset() -> bool:
    return st.session_state.get(_WORKING_KEY) is not None


def get_original_df() -> pd.DataFrame | None:
    return st.session_state.get(_ORIGINAL_KEY)


def get_working_df() -> pd.DataFrame | None:
    return st.session_state.get(_WORKING_KEY)


def get_active_name() -> str | None:
    return st.session_state.get(_NAME_KEY)


def commit_transformation(new_df: pd.DataFrame, description: str) -> None:
    """Remplace la version de travail et mémorise l'état précédent pour pouvoir l'annuler."""
    history = list(st.session_state.get(_HISTORY_KEY, []))
    history.append({"description": description, "avant": get_working_df()})
    st.session_state[_HISTORY_KEY] = history[-MAX_HISTORY:]
    st.session_state[_WORKING_KEY] = new_df


def undo_last_step() -> str | None:
    """Annule la dernière transformation et retourne sa description."""
    history = list(st.session_state.get(_HISTORY_KEY, []))
    if not history:
        return None
    last = history.pop()
    st.session_state[_WORKING_KEY] = last["avant"]
    st.session_state[_HISTORY_KEY] = history
    return last["description"]


def get_history() -> list[str]:
    """Liste des descriptions des transformations appliquées, dans l'ordre."""
    return [step["description"] for step in st.session_state.get(_HISTORY_KEY, [])]


def reset_to_original() -> None:
    """Restaure la version originale du jeu de données et efface l'historique."""
    st.session_state[_WORKING_KEY] = st.session_state.get(_ORIGINAL_KEY)
    st.session_state[_HISTORY_KEY] = []