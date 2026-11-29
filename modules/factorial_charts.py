"""Graphiques des analyses factorielles (ACP, AFC, ACM) avec Plotly."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def scree_figure(percentages, labels, title: str) -> go.Figure:
    values = [float(v) for v in percentages]
    fig = go.Figure(go.Bar(
        x=list(labels),
        y=values,
        text=[f"{v:.1f} %" for v in values],
        textposition="outside",
    ))
    fig.update_layout(title=title, xaxis_title="Axe ou composante", yaxis_title="Pourcentage d'inertie (%)")
    return fig


def correlation_circle_figure(loadings: pd.DataFrame, cx: str, cy: str) -> go.Figure:
    theta = np.linspace(0, 2 * np.pi, 300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta), mode="lines",
        line=dict(color="lightgrey"), hoverinfo="skip", showlegend=False,
    ))
    for name in loadings.index:
        x, y = float(loadings.loc[name, cx]), float(loadings.loc[name, cy])
        fig.add_annotation(
            x=x, y=y, ax=0, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowcolor="#1F6FEB",
            text=str(name), font=dict(size=12),
        )
    fig.update_layout(
        title="Cercle des corrélations",
        xaxis=dict(title=cx, range=[-1.1, 1.1], zeroline=True),
        yaxis=dict(title=cy, range=[-1.1, 1.1], scaleanchor="x", scaleratio=1, zeroline=True),
        height=550,
        showlegend=False,
    )
    return fig


def scatter_figure(points: pd.DataFrame, x: str, y: str, title: str,
                   color: str | None = None, text: str | None = None) -> go.Figure:
    fig = px.scatter(points, x=x, y=y, color=color, text=text, title=title, opacity=0.7)
    if text:
        fig.update_traces(textposition="top center")
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_vline(x=0, line_dash="dot", line_color="grey")
    return fig


def biplot_figure(rows: pd.DataFrame, cols: pd.DataFrame, cx: str, cy: str, title: str) -> go.Figure:
    """Carte des lignes (cercles) et des colonnes (triangles) sur deux axes."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rows[cx], y=rows[cy], mode="markers+text",
        text=rows.index.astype(str), textposition="top center",
        name="Lignes", marker=dict(symbol="circle", size=10),
    ))
    fig.add_trace(go.Scatter(
        x=cols[cx], y=cols[cy], mode="markers+text",
        text=cols.index.astype(str), textposition="bottom center",
        name="Colonnes", marker=dict(symbol="triangle-up", size=12),
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_vline(x=0, line_dash="dot", line_color="grey")
    fig.update_layout(title=title, xaxis_title=cx, yaxis_title=cy)
    return fig