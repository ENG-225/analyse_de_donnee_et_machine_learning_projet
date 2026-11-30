"""Composants d'interface partagés : thème, bandeaux, cartes, indicateurs et barre latérale.

Toutes les valeurs affichées depuis les données de l'utilisateur sont échappées (html.escape).
"""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from utils.state import get_active_name, get_working_df, has_dataset

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def load_css() -> None:
    """Injecte la feuille de style du thème StatLab."""
    css_file = ASSETS_DIR / "style.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str, badges=()) -> None:
    badge_html = "".join(f'<span class="sl-badge">{html.escape(b)}</span>' for b in badges)
    st.markdown(
        f'<div class="sl-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>'
        f'<div class="sl-badges">{badge_html}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, caption: str = "") -> None:
    """En-tête compact pour les pages d'analyse."""
    st.markdown(
        f'<div class="sl-page-header"><span class="sl-page-icon">{html.escape(icon)}</span>'
        f'<div><h2>{html.escape(title)}</h2><p>{html.escape(caption)}</p></div></div>',
        unsafe_allow_html=True,
    )


def section_card(title: str, text: str) -> None:
    st.markdown(
        f'<div class="sl-card"><h3>{html.escape(title)}</h3><p>{html.escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


def kpi_cards(items) -> None:
    """items : liste de tuples (icône, libellé, valeur)."""
    cards = "".join(
        f'<div class="sl-kpi"><div class="sl-kpi-icon">{html.escape(icon)}</div>'
        f'<div class="sl-kpi-value">{html.escape(str(value))}</div>'
        f'<div class="sl-kpi-label">{html.escape(label)}</div></div>'
        for icon, label, value in items
    )
    st.markdown(f'<div class="sl-grid">{cards}</div>', unsafe_allow_html=True)


def feature_cards(items) -> None:
    """items : liste de tuples (numéro, titre, description)."""
    cards = "".join(
        f'<div class="sl-feature"><span class="sl-step">{html.escape(num)}</span>'
        f'<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>'
        for num, title, text in items
    )
    st.markdown(f'<div class="sl-grid sl-grid-features">{cards}</div>', unsafe_allow_html=True)


def sidebar_info() -> None:
    """Carte du jeu de données actif dans la barre latérale."""
    with st.sidebar:
        st.markdown("#### Jeu de données actif")
        if has_dataset():
            df = get_working_df()
            name = html.escape(get_active_name() or "")
            st.markdown(
                f'<div class="sl-side-card"><strong>{name}</strong><br>'
                f'{df.shape[0]:,} lignes · {df.shape[1]} colonnes</div>'.replace(",", " "),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sl-side-card sl-side-empty">Aucune donnée chargée.<br>'
                'Commencez par la page <strong>Accueil</strong>.</div>',
                unsafe_allow_html=True,
            )


def require_dataset() -> None:
    """Interrompt la page si aucune donnée n'est chargée, avec une indication claire."""
    if not has_dataset():
        st.info("Aucune donnée n'est chargée. Importez un fichier depuis la page **Accueil** (menu de gauche).")
        st.stop()