"""Graphiques propres au Machine Learning (Plotly)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix


def importance_figure(table: pd.DataFrame, label_col: str, value_col: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=table[value_col], y=table[label_col], orientation="h"))
    fig.update_layout(title=title, xaxis_title=value_col, yaxis=dict(autorange="reversed"),
                      height=max(300, 28 * len(table) + 120))
    return fig


def comparison_figure(comparison: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=comparison["Modèle"], y=comparison[column],
                           text=[f"{v:.3f}" for v in comparison[column]], textposition="outside"))
    fig.update_layout(title=title, yaxis_title=column)
    return fig


def confusion_matrix_figure(y_true, pred, labels: list[str]) -> go.Figure:
    matrix = confusion_matrix(np.asarray(y_true), np.asarray(pred), labels=list(range(len(labels))))
    fig = go.Figure(go.Heatmap(
        z=matrix, x=[f"Prédit : {lab}" for lab in labels], y=[f"Réel : {lab}" for lab in labels],
        colorscale="Blues", showscale=False, texttemplate="%{z}", textfont=dict(size=16),
    ))
    fig.update_layout(title="Matrice de confusion (jeu de test)", yaxis=dict(autorange="reversed"))
    return fig