"""Graphiques des modèles de régression et de classification (Plotly)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats


def residuals_vs_fitted_figure(fitted, residuals) -> go.Figure:
    fig = px.scatter(
        x=np.asarray(fitted), y=np.asarray(residuals), opacity=0.7,
        labels={"x": "Valeurs prédites", "y": "Résidus"},
        title="Résidus en fonction des valeurs prédites",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    return fig


def qq_figure(values, title: str) -> go.Figure:
    arr = np.asarray(values, dtype=float)
    arr = np.sort(arr[np.isfinite(arr)])
    (osm, osr), (slope, intercept, _) = stats.probplot(arr, dist="norm")
    line_x = np.array([osm[0], osm[-1]])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Résidus studentisés"))
    fig.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="Droite de référence"))
    fig.update_layout(title=title, xaxis_title="Quantiles théoriques (loi normale)",
                      yaxis_title="Quantiles observés")
    return fig


def cook_figure(cooks, threshold: float, labels) -> go.Figure:
    fig = go.Figure(go.Bar(x=[str(v) for v in labels], y=np.asarray(cooks)))
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Seuil 4/n")
    fig.update_layout(
        title="Distance de Cook par observation",
        xaxis=dict(title="Observation", showticklabels=False),
        yaxis_title="Distance de Cook",
    )
    return fig


def actual_vs_predicted_figure(y, pred) -> go.Figure:
    fig = px.scatter(
        x=np.asarray(pred), y=np.asarray(y), opacity=0.7,
        labels={"x": "Valeurs prédites (test)", "y": "Valeurs observées (test)"},
        title="Valeurs observées en fonction des valeurs prédites (test)",
    )
    low = float(min(np.min(y), np.min(pred)))
    high = float(max(np.max(y), np.max(pred)))
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                             line=dict(dash="dot", color="grey"), name="Prédiction parfaite"))
    return fig


def roc_figure(fpr, tpr, auc: float, point=None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
                             line=dict(dash="dot", color="grey")))
    if point is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name="Seuil choisi",
                                 marker=dict(size=12, color="red")))
    fig.update_layout(title="Courbe ROC", xaxis_title="1 − spécificité (taux de faux positifs)",
                      yaxis_title="Sensibilité (taux de vrais positifs)")
    return fig


def pr_figure(recall, precision, ap: float, baseline: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"Précision-rappel (AP = {ap:.3f})"))
    fig.add_hline(y=baseline, line_dash="dot", line_color="grey", annotation_text="Référence (proportion de positifs)")
    fig.update_layout(title="Courbe précision-rappel", xaxis_title="Rappel", yaxis_title="Précision")
    return fig


def calibration_figure(prob_pred, prob_true) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Modèle"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibration parfaite",
                             line=dict(dash="dot", color="grey")))
    fig.update_layout(title="Courbe de calibration", xaxis_title="Probabilité prédite moyenne",
                      yaxis_title="Proportion observée de positifs")
    return fig


def threshold_rates_figure(grid: pd.DataFrame, chosen: float) -> go.Figure:
    fig = go.Figure()
    for column in ("Précision", "Rappel", "F1"):
        fig.add_trace(go.Scatter(x=grid["Seuil"], y=grid[column], mode="lines+markers", name=column))
    fig.add_vline(x=chosen, line_dash="dash", line_color="red", annotation_text="Seuil choisi")
    fig.update_layout(title="Précision, rappel et F1 selon le seuil", xaxis_title="Seuil",
                      yaxis_title="Valeur", yaxis_range=[0, 1.05])
    return fig


def threshold_errors_figure(grid: pd.DataFrame, chosen: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid["Seuil"], y=grid["FP"], mode="lines+markers", name="Faux positifs"))
    fig.add_trace(go.Scatter(x=grid["Seuil"], y=grid["FN"], mode="lines+markers", name="Faux négatifs"))
    fig.add_vline(x=chosen, line_dash="dash", line_color="red", annotation_text="Seuil choisi")
    fig.update_layout(title="Faux positifs et faux négatifs selon le seuil", xaxis_title="Seuil",
                      yaxis_title="Nombre d'observations")
    return fig


def confusion_figure(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    fig = go.Figure(go.Heatmap(
        z=z,
        x=["Prédit négatif", "Prédit positif"],
        y=["Réel négatif", "Réel positif"],
        colorscale="Blues",
        showscale=False,
        texttemplate="%{z}",
        textfont=dict(size=18),
        yaxis="y",
    ))
    fig.update_layout(title="Matrice de confusion", yaxis=dict(autorange="reversed"))
    return fig