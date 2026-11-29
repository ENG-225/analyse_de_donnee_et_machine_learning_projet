"""Graphiques de l'apprentissage Keras (Plotly)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def learning_curve_figure(history: dict, key: str, title: str) -> go.Figure:
    values = history[key]
    epochs = list(range(1, len(values) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=values, mode="lines", name="Entraînement"))
    val_key = f"val_{key}"
    if val_key in history:
        fig.add_trace(go.Scatter(x=epochs, y=history[val_key], mode="lines", name="Validation"))
    fig.update_layout(title=title, xaxis_title="Époque", yaxis_title=key)
    return fig


def gap_figure(history: dict) -> go.Figure:
    """Écart validation − entraînement par époque : une hausse progressive signale un surapprentissage."""
    train = np.asarray(history["loss"], dtype=float)
    val = np.asarray(history["val_loss"], dtype=float)
    epochs = list(range(1, len(train) + 1))
    fig = go.Figure(go.Scatter(x=epochs, y=val - train, mode="lines+markers", name="Validation − entraînement"))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.update_layout(title="Écart entre validation et entraînement", xaxis_title="Époque", yaxis_title="Écart de perte")
    return fig