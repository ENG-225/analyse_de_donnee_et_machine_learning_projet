"""Graphiques interactifs de l'analyse univariée (Plotly).

Chaque fonction retourne une figure Plotly, sans dépendance à Streamlit.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy import stats

DENSITY_POINTS = 200


def _array(values) -> np.ndarray:
    """Tableau de floats sans valeurs manquantes."""
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_layout(xaxis_visible=False, yaxis_visible=False)
    return fig


def kde_curve(values):
    """Courbe de densité par noyau gaussien. Retourne (None, None) si elle n'est pas calculable."""
    arr = _array(values)
    if len(arr) < 3 or np.std(arr) == 0:
        return None, None
    try:
        kde = stats.gaussian_kde(arr)
    except (np.linalg.LinAlgError, ValueError):
        return None, None
    grid = np.linspace(arr.min(), arr.max(), DENSITY_POINTS)
    return grid, kde(grid)


def histogram_figure(values, name: str, nbins: int) -> go.Figure:
    arr = _array(values)
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=arr, nbinsx=nbins, histnorm="probability density",
        name="Histogramme", opacity=0.75,
    ))
    grid, density = kde_curve(arr)
    if grid is not None:
        fig.add_trace(go.Scatter(x=grid, y=density, mode="lines", name="Courbe de densité", line=dict(width=3)))
    fig.update_layout(
        title=f"Histogramme de {name}", xaxis_title=name, yaxis_title="Densité", bargap=0.05,
    )
    return fig


def density_figure(values, name: str) -> go.Figure:
    grid, density = kde_curve(values)
    if grid is None:
        return _empty_figure("Courbe de densité non calculable (variance nulle ou données insuffisantes).")
    fig = go.Figure(go.Scatter(x=grid, y=density, mode="lines", fill="tozeroy", name="Densité"))
    fig.update_layout(title=f"Courbe de densité de {name}", xaxis_title=name, yaxis_title="Densité")
    return fig


def boxplot_figure(values, name: str) -> go.Figure:
    fig = go.Figure(go.Box(y=_array(values), name=name, boxpoints="outliers"))
    fig.update_layout(title=f"Boîte à moustaches de {name}", yaxis_title=name)
    return fig


def violin_figure(values, name: str) -> go.Figure:
    fig = go.Figure(go.Violin(
        y=_array(values), name=name, box_visible=True, meanline_visible=True, points="outliers",
    ))
    fig.update_layout(title=f"Diagramme en violon de {name}", yaxis_title=name)
    return fig


def qq_figure(values, name: str) -> go.Figure:
    """QQ-plot : les points doivent suivre la droite de référence si la variable est normale."""
    arr = np.sort(_array(values))
    if len(arr) < 2 or np.std(arr) == 0:
        return _empty_figure("QQ-plot non calculable (variance nulle ou données insuffisantes).")
    (osm, osr), (slope, intercept, _) = stats.probplot(arr, dist="norm")
    line_x = np.array([osm[0], osm[-1]])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Observations"))
    fig.add_trace(go.Scatter(
        x=line_x, y=slope * line_x + intercept, mode="lines",
        name="Droite de référence (loi normale)",
    ))
    fig.update_layout(
        title=f"QQ-plot de {name}",
        xaxis_title="Quantiles théoriques (loi normale)",
        yaxis_title="Quantiles observés",
    )
    return fig


def ecdf_figure(values, name: str) -> go.Figure:
    """Fonction de répartition empirique : part des observations inférieures ou égales à x."""
    arr = np.sort(_array(values))
    if len(arr) == 0:
        return _empty_figure("Aucune valeur à représenter.")
    y = np.arange(1, len(arr) + 1) / len(arr)
    fig = go.Figure(go.Scatter(x=arr, y=y, mode="lines", line_shape="hv", name="Répartition empirique"))
    fig.update_layout(
        title=f"Fonction de répartition empirique de {name}",
        xaxis_title=name,
        yaxis_title="Proportion cumulée",
    )
    return fig


def bar_figure(table, name: str) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=table["Modalité"], y=table["Effectif"],
        text=table["Effectif"], textposition="outside",
    ))
    fig.update_layout(title=f"Répartition de {name}", xaxis_title=name, yaxis_title="Effectif")
    return fig


def pie_figure(table, name: str) -> go.Figure:
    fig = go.Figure(go.Pie(labels=table["Modalité"], values=table["Effectif"], hole=0.3))
    fig.update_layout(title=f"Répartition de {name}")
    return fig