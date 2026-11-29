"""Caches Streamlit bornés pour les calculs reproductibles sur les données.

Attention : st.cache_data est partagé par tous les onglets et sessions du serveur.
L'application est conçue pour un usage local, mono-utilisateur. Ne la déployez pas en multi-utilisateurs
sans revoir ces caches. Les bornes (max_entries, ttl) limitent la durée de conservation des données.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.loader import load_dataset
from modules.profiling import dashboard_summary, infer_types, outliers_summary, variable_summary
from modules.univariate import describe_numeric, frequency_table, numeric_values, run_normality_tests

CACHE_OPTIONS = {"max_entries": 10, "ttl": 1800}


@st.cache_data(show_spinner="Lecture du fichier…", **CACHE_OPTIONS)
def cached_load_dataset(raw: bytes, filename: str, sheet_name: str | None) -> pd.DataFrame:
    return load_dataset(raw, filename, sheet_name)


@st.cache_data(show_spinner="Analyse des variables…", **CACHE_OPTIONS)
def cached_profile(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    types = infer_types(df)
    return types, variable_summary(df, types)


@st.cache_data(show_spinner=False, **CACHE_OPTIONS)
def cached_dashboard(df: pd.DataFrame, types: pd.Series) -> dict:
    return dashboard_summary(df, types)


@st.cache_data(show_spinner=False, **CACHE_OPTIONS)
def cached_outliers(df: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    return outliers_summary(df, types)


@st.cache_data(show_spinner=False, **CACHE_OPTIONS)
def cached_describe(series: pd.Series) -> dict:
    return describe_numeric(series)


@st.cache_data(show_spinner="Calcul des tests de normalité…", **CACHE_OPTIONS)
def cached_normality(series: pd.Series, reference_mu: float | None, reference_sigma: float | None) -> list[dict]:
    return run_normality_tests(numeric_values(series), reference_mu, reference_sigma)


@st.cache_data(show_spinner=False, **CACHE_OPTIONS)
def cached_frequency(series: pd.Series, include_missing: bool, sort_by: str,
                     modalities: tuple[str, ...] | None) -> pd.DataFrame:
    return frequency_table(series, include_missing=include_missing, sort_by=sort_by, modalities=modalities)