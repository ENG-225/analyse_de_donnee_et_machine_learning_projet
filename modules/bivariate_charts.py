"""Graphiques de l'analyse bivariée (Plotly)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MOSAIC_LABEL_MIN_AREA = 0.01
RESIDUAL_SCALE = 4.0


def missing_pattern_figure(df: pd.DataFrame, columns, max_rows: int = 300) -> go.Figure:
    """Carte de présence des valeurs : bleu = observé, rouge = manquant (aperçu des premières lignes)."""
    sub = df[list(columns)].head(max_rows)
    z = sub.isna().T.astype(int).to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z,
        x=list(range(1, sub.shape[0] + 1)),
        y=[str(c) for c in columns],
        colorscale=[[0, "#1F6FEB"], [1, "#D62728"]],
        zmin=0, zmax=1,
        showscale=False,
        hovertemplate="Ligne %{x}<br>%{y} : manquant = %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Valeurs manquantes (aperçu des {sub.shape[0]} premières lignes)",
        xaxis_title="Ligne",
        height=max(200, 60 * len(columns) + 120),
    )
    return fig


def scatter_figure(points: pd.DataFrame, x: str, y: str, intercept: float, slope: float,
                   lowess_curve=None, atypical: pd.Series | None = None) -> go.Figure:
    data = points[[x, y]].copy()
    if atypical is not None:
        flags = atypical.reindex(data.index).fillna(False).astype(bool)
        data["Atypique"] = np.where(flags, "oui", "non")
        fig = px.scatter(
            data, x=x, y=y, color="Atypique", opacity=0.7,
            color_discrete_map={"non": "#1F6FEB", "oui": "#D62728"},
            title=f"Nuage de points : {x} × {y}",
        )
    else:
        fig = px.scatter(data, x=x, y=y, opacity=0.7, title=f"Nuage de points : {x} × {y}")

    xs = np.linspace(data[x].min(), data[x].max(), 100)
    fig.add_trace(go.Scatter(
        x=xs, y=intercept + slope * xs, mode="lines", name="Régression linéaire",
        line=dict(color="black", width=2),
    ))
    if lowess_curve is not None:
        fig.add_trace(go.Scatter(
            x=lowess_curve[:, 0], y=lowess_curve[:, 1], mode="lines", name="LOWESS",
            line=dict(color="orange", width=2, dash="dash"),
        ))
    fig.update_layout(xaxis_title=x, yaxis_title=y)
    return fig


def correlation_heatmap(corr: pd.DataFrame, title: str):
    return px.imshow(
        corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
        text_auto=".2f", title=title, aspect="auto",
    )


def boxplot_by_group(sub: pd.DataFrame, title: str):
    return px.box(sub, x="groupe", y="valeur", points="outliers", title=title,
                  labels={"groupe": "Groupe", "valeur": "Valeur"})


def violin_by_group(sub: pd.DataFrame, title: str):
    return px.violin(sub, x="groupe", y="valeur", box=True, points="outliers", title=title,
                     labels={"groupe": "Groupe", "valeur": "Valeur"})


def _residual_color(residual: float) -> str:
    intensity = min(abs(residual) / RESIDUAL_SCALE, 1.0)
    alpha = 0.25 + 0.75 * intensity
    if residual >= 0:
        return f"rgba(214,39,40,{alpha:.2f})"
    return f"rgba(31,111,235,{alpha:.2f})"


def mosaic_figure(table: pd.DataFrame, expected: pd.DataFrame, title: str) -> go.Figure:
    """Diagramme en mosaïque : largeur = effectif de la colonne, couleur = résidu de Pearson.

    Rouge : cellule plus fréquente qu'attendu sous l'indépendance. Bleu : moins fréquente.
    """
    obs = table.to_numpy(dtype=float)
    exp = expected.to_numpy(dtype=float)
    n = obs.sum()
    residuals = (obs - exp) / np.sqrt(exp)
    col_totals = obs.sum(axis=0)

    fig = go.Figure()
    hover_x, hover_y, hover_text = [], [], []
    x0 = 0.0
    for j, col_name in enumerate(table.columns):
        width = col_totals[j] / n
        y0 = 0.0
        for i, row_name in enumerate(table.index):
            height = obs[i, j] / col_totals[j]
            res = residuals[i, j]
            fig.add_shape(
                type="rect", x0=x0, x1=x0 + width, y0=y0, y1=y0 + height,
                fillcolor=_residual_color(res), line=dict(color="white", width=2), layer="below",
            )
            if width * height > MOSAIC_LABEL_MIN_AREA:
                fig.add_annotation(
                    x=x0 + width / 2, y=y0 + height / 2, text=f"{int(obs[i, j])}",
                    showarrow=False, font=dict(size=11),
                )
            hover_x.append(x0 + width / 2)
            hover_y.append(y0 + height / 2)
            hover_text.append(
                f"{row_name} × {col_name}<br>Effectif : {int(obs[i, j])}"
                f"<br>Effectif attendu : {exp[i, j]:.1f}<br>Résidu : {res:.2f}"
            )
            y0 += height
        x0 += width

    fig.add_trace(go.Scatter(
        x=hover_x, y=hover_y, mode="markers", marker=dict(opacity=0),
        text=hover_text, hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        title=title,
        xaxis=dict(range=[0, 1], showgrid=False, showticklabels=False,
                   title="Largeur = répartition des colonnes"),
        yaxis=dict(range=[0, 1], showgrid=False, title="Répartition des lignes au sein de chaque colonne"),
        height=520,
    )
    return fig