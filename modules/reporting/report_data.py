"""Contenu du rapport. Chaque élément est calculé à partir des données ou des résultats de session."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations

import pandas as pd
import plotly.express as px

from modules import bivariate as bv
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC, missing_by_column
from modules.univariate import UnivariateError, describe_numeric, numeric_values, shapiro_test

SECTION_KEYS = ("description", "missing", "transformations", "descriptive", "tests", "models", "synthesis")
MAX_NUMERIC_DESCRIPTIVE = 30
MAX_CATEGORICAL_FREQ = 5
MAX_NORMALITY = 5
MAX_PAIRS = 5
MAX_CORRELATION_VARS = 20
MAX_CAT_PAIRS_VARS = 4
MAX_FIGURES = 6
ALPHA = 0.05


@dataclass
class Table:
    caption: str
    frame: pd.DataFrame


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


@dataclass
class ReportContent:
    title: str
    generated_at: str
    dataset_name: str
    sections: list[Section]


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _numeric_columns(df, types, selected):
    if selected:
        return [c for c in selected if c in df.columns]
    return [c for c in df.columns if types[c] == NUMERIC]


def _categorical_columns(df, types, selected):
    if selected:
        return [c for c in selected if c in df.columns]
    return [c for c in df.columns if types[c] in (CATEGORICAL, BOOLEAN)]


def dataset_section(df, types, name: str, facts: dict) -> Section:
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = float(df.isna().sum().sum() / total_cells * 100) if total_cells else 0.0
    general = pd.DataFrame(
        [
            ("Nom du fichier", name),
            ("Observations", int(len(df))),
            ("Variables", int(df.shape[1])),
            ("Doublons", int(df.duplicated().sum())),
            ("Observations complètes", int(len(df.dropna()))),
            ("Valeurs manquantes (% du total)", round(missing_pct, 2)),
        ],
        columns=["Indicateur", "Valeur"],
    )
    types_table = pd.DataFrame({
        "Variable": [str(c) for c in df.columns],
        "Type statistique": [str(types[c]) for c in df.columns],
        "Type pandas": [str(df[c].dtype) for c in df.columns],
    })
    facts.update(rows=int(len(df)), cols=int(df.shape[1]))
    return Section(
        "Description du jeu de données",
        [f"Le jeu de données « {name} » contient {len(df)} observations et {df.shape[1]} variables."],
        [Table("Indicateurs généraux", general), Table("Dimensions et types de variables", types_table)],
    )


def missing_section(df, facts: dict) -> Section:
    table = missing_by_column(df)
    n_vars = int((df.isna().sum() > 0).sum())
    facts["missing_vars"] = n_vars
    text = (
        f"{n_vars} variable(s) sur {df.shape[1]} présentent au moins une valeur manquante."
        if n_vars else "Aucune valeur manquante n'a été détectée."
    )
    return Section("Bilan des valeurs manquantes", [text], [Table("Valeurs manquantes par variable", table)])


def transformations_section(history: list[str]) -> Section:
    if not history:
        paragraphs = ["Aucune transformation n'a été appliquée : les analyses portent sur les données originales."]
    else:
        paragraphs = [f"{i}. {step}" for i, step in enumerate(history, 1)]
    return Section("Transformations effectuées", paragraphs)


def descriptive_section(df, types, selected_numeric, selected_categorical) -> Section:
    numeric = _numeric_columns(df, types, selected_numeric)[:MAX_NUMERIC_DESCRIPTIVE]
    rows = []
    for col in numeric:
        try:
            d = describe_numeric(df[col])
        except UnivariateError:
            continue
        rows.append({
            "Variable": str(col), "Effectif": d["Effectif"], "Moyenne": d["Moyenne"],
            "Médiane": d["Médiane"], "Écart-type": d["Écart-type"], "Minimum": d["Minimum"],
            "Maximum": d["Maximum"], "Q1": d["Premier quartile (Q1)"],
            "Q3": d["Troisième quartile (Q3)"], "Asymétrie": d["Coefficient d'asymétrie"],
        })
    tables = []
    if rows:
        tables.append(Table("Statistiques descriptives des variables numériques", pd.DataFrame(rows)))

    freq_rows = []
    for col in _categorical_columns(df, types, selected_categorical)[:MAX_CATEGORICAL_FREQ]:
        total = int(df[col].notna().sum())
        counts = df[col].dropna().astype(str).value_counts().head(10)
        for level, count in counts.items():
            freq_rows.append({
                "Variable": str(col), "Modalité": level, "Effectif": int(count),
                "Pourcentage (%)": round(count / total * 100, 2) if total else None,
            })
    if freq_rows:
        tables.append(Table("Fréquences des variables catégorielles (10 premières modalités)", pd.DataFrame(freq_rows)))

    paragraphs = [] if tables else ["Aucune variable à décrire n'a été sélectionnée."]
    return Section("Statistiques descriptives", paragraphs, tables)


def tests_section(df, types, selected_numeric, selected_categorical, facts: dict) -> Section:
    tables, paragraphs = [], []

    normality_rows = []
    for col in _numeric_columns(df, types, selected_numeric)[:MAX_NORMALITY]:
        res = shapiro_test(numeric_values(df[col]))
        if res["Applicable"]:
            normality_rows.append({
                "Variable": str(col), "Test": "Shapiro-Wilk",
                "Statistique W": round(res["Valeur de la statistique"], 4),
                "p-value": round(res["p-value"], 4),
                "Décision (seuil 5 %)": res["Décision"],
                "Observations": res["Observations utilisées"],
            })
    if normality_rows:
        rejected = sum(1 for r in normality_rows if r["Décision (seuil 5 %)"] == "rejetée")
        facts.update(normal_tested=len(normality_rows), normal_rejected=rejected)
        tables.append(Table(
            "Test de normalité (H0 : la variable suit une loi normale ; rejet si p < 5 %)",
            pd.DataFrame(normality_rows),
        ))

    numeric_all = _numeric_columns(df, types, selected_numeric)[:MAX_CORRELATION_VARS]
    pairs = []
    for a, b in combinations(numeric_all, 2):
        pair = pd.DataFrame({
            a: pd.to_numeric(df[a], errors="coerce"),
            b: pd.to_numeric(df[b], errors="coerce"),
        }).dropna()
        if len(pair) >= bv.MIN_PAIRS and pair[a].nunique() > 1 and pair[b].nunique() > 1:
            res = bv.pearson_test(pair[a].to_numpy(float), pair[b].to_numpy(float))
            pairs.append({
                "Variable 1": str(a), "Variable 2": str(b),
                "r de Pearson": round(res["r"], 4), "p-value": round(res["p"], 4),
                "Observations": int(len(pair)),
                "Décision (seuil 5 %)": "significative" if res["p"] < ALPHA else "non significative",
            })
    if pairs:
        pairs.sort(key=lambda r: abs(r["r de Pearson"]), reverse=True)
        pairs = pairs[:MAX_PAIRS]
        significant = sum(1 for r in pairs if r["Décision (seuil 5 %)"] == "significative")
        facts.update(pairs_tested=len(pairs), pairs_significant=significant)
        strongest = pairs[0]
        paragraphs.append(
            f"La corrélation la plus forte est entre « {strongest['Variable 1']} » et « {strongest['Variable 2']} » "
            f"(r = {strongest['r de Pearson']}, relation {bv.interpret_strength(strongest['r de Pearson'])}). "
            "Une corrélation ne démontre pas une relation causale."
        )
        tables.append(Table("Corrélations de Pearson (paires les plus fortes)", pd.DataFrame(pairs)))

    chi_rows = []
    for a, b in combinations(_categorical_columns(df, types, selected_categorical)[:MAX_CAT_PAIRS_VARS], 2):
        try:
            table, _ = bv.prepare_contingency(df, a, b)
            chi = bv.chi2_analysis(table)
        except bv.BivariateError:
            continue
        chi_rows.append({
            "Variable 1": str(a), "Variable 2": str(b),
            "Khi-deux": round(chi["chi2"], 3), "ddl": chi["ddl"], "p-value": round(chi["p"], 4),
            "V de Cramér": round(chi["V"], 3),
            "Force de l'association": bv.interpret_cramer(chi["V"]),
            "Conditions du khi-deux": "respectées" if bv.chi2_is_reliable(chi) else "non respectées",
        })
    if chi_rows:
        significant = sum(1 for r in chi_rows if r["p-value"] < ALPHA)
        facts.update(chi_tested=len(chi_rows), chi_significant=significant)
        tables.append(Table("Tests du khi-deux d'indépendance", pd.DataFrame(chi_rows)))

    if not tables:
        paragraphs.append("Aucun test n'a pu être calculé avec les variables disponibles.")
    return Section("Tests statistiques et interprétations", paragraphs, tables)


def models_section(extras: dict, facts: dict) -> Section | None:
    gc = extras.get("gcmp_output")
    ml = extras.get("ml_output")
    dl_state = extras.get("dl_output")

    if gc:
        metric = gc["metric"]
        table = pd.DataFrame([{
            "Modèle": r["label"], "Statut": r["status"],
            f"{metric} validation": r["main_values"]["val"],
            f"{metric} test": r["main_values"]["test"],
        } for r in gc["results"]])
        best = gc["best"]
        if best:
            facts["best_model"] = f"{best['label']} ({metric} validation = {_fmt(best['main_values']['val'])})"
        paragraphs = [
            "Comparaison réalisée sur un protocole unique entraînement / validation / test. "
            "Le meilleur modèle est choisi sur la validation ; le test sert à la vérification finale."
        ]
        return Section("Résultats des modèles", paragraphs, [Table("Comparaison globale", table)])

    if ml:
        best = ml["best"]
        facts["best_model"] = best["label"] if best else None
        paragraphs = [
            f"Comparaison de modèles de Machine Learning ({ml['metric_label']}). "
            "Le classement repose sur la validation croisée de l'entraînement."
        ]
        return Section("Résultats des modèles", paragraphs, [Table("Comparaison Machine Learning", ml["comparison"])])

    if dl_state:
        metrics = pd.DataFrame([dl_state["evaluation"]["metrics"]])
        paragraphs = ["Résultats du réseau de neurones sur le jeu de test (évaluation finale)."]
        return Section("Résultats des modèles", paragraphs, [Table("Métriques du réseau de neurones", metrics)])

    return None


def synthesis_section(facts: dict) -> Section:
    paragraphs = []
    if "rows" in facts:
        paragraphs.append(f"Le jeu de données compte {facts['rows']} observations et {facts['cols']} variables.")
    if "missing_vars" in facts:
        paragraphs.append(f"{facts['missing_vars']} variable(s) présente(nt) des valeurs manquantes.")
    if facts.get("normal_tested"):
        paragraphs.append(
            f"Le test de Shapiro-Wilk rejette la normalité au seuil de 5 % pour {facts['normal_rejected']} "
            f"variable(s) sur {facts['normal_tested']} testée(s)."
        )
    if facts.get("pairs_tested"):
        paragraphs.append(
            f"{facts['pairs_significant']} paire(s) de variables numériques présente(nt) une corrélation de Pearson "
            "significative au seuil de 5 %."
        )
    if facts.get("chi_tested"):
        paragraphs.append(
            f"{facts['chi_significant']} couple(s) de variables catégorielles présente(nt) une dépendance "
            "significative au seuil de 5 %."
        )
    if facts.get("best_model"):
        paragraphs.append(
            f"Meilleur modèle selon la validation : {facts['best_model']}. Les conclusions sur la performance "
            "doivent être lues sur le jeu de test."
        )
    paragraphs.append(
        "Ces constats décrivent les données et les résultats calculés. Ils ne démontrent pas de relation causale "
        "et doivent être validés selon les hypothèses de chaque méthode."
    )
    return Section("Synthèse", paragraphs)


def build_figures(df, types, numeric_vars, categorical_vars) -> list[tuple[str, object]]:
    """Graphiques Plotly : histogrammes pour le numérique, barres pour le catégoriel."""
    figures = []
    for col in numeric_vars[:MAX_FIGURES]:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        frame = values.to_frame(name=str(col))
        fig = px.histogram(frame, x=str(col), nbins=30, title=f"Histogramme de {col}")
        figures.append((f"Histogramme : {col}", fig))
    for col in categorical_vars[:MAX_FIGURES]:
        counts = (
            df[col].dropna().astype(str).value_counts().head(15)
            .rename_axis("Modalité").reset_index(name="Effectif")
        )
        if counts.empty:
            continue
        fig = px.bar(counts, x="Modalité", y="Effectif", title=f"Répartition de {col}")
        figures.append((f"Répartition : {col}", fig))
    return figures[:MAX_FIGURES]


def build_report(df, types, *, title: str, name: str, history: list[str], extras: dict,
                 include=None, selected_numeric=None, selected_categorical=None) -> ReportContent:
    include = set(include) if include is not None else set(SECTION_KEYS)
    facts: dict = {}
    sections: list[Section] = []

    if "description" in include:
        sections.append(dataset_section(df, types, name, facts))
    if "missing" in include:
        sections.append(missing_section(df, facts))
    if "transformations" in include:
        sections.append(transformations_section(history))
    if "descriptive" in include:
        sections.append(descriptive_section(df, types, selected_numeric, selected_categorical))
    if "tests" in include:
        sections.append(tests_section(df, types, selected_numeric, selected_categorical, facts))
    if "models" in include:
        section = models_section(extras, facts)
        if section is not None:
            sections.append(section)
    if "synthesis" in include:
        sections.append(synthesis_section(facts))

    return ReportContent(
        title=title,
        generated_at=datetime.now().strftime("%d/%m/%Y %H:%M"),
        dataset_name=name,
        sections=sections,
    )