"""Calcule les résultats attendus sur le jeu de test et les écrit dans data/resultats_attendus.md.

Les valeurs sont calculées par les modules de l'application, jamais saisies à la main.
Relancez ce script après toute modification de la génération des données.
Usage : .venv\\Scripts\\python.exe data\\generer_resultats_attendus.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules import bivariate as bv  # noqa: E402
from modules import univariate as uv  # noqa: E402
from modules.profiling import infer_types, outlier_mask  # noqa: E402

DATA = ROOT / "data" / "donnees_exemple.csv"
OUTPUT = ROOT / "data" / "resultats_attendus.md"


def main() -> None:
    df = pd.read_csv(DATA, sep=";", encoding="utf-8-sig")
    types = infer_types(df)
    lines = ["# Résultats attendus sur donnees_exemple.csv", ""]
    lines.append("Valeurs calculées par le script generer_resultats_attendus.py, à comparer avec l'application.")
    lines.append("")

    lines.append("## Dimensions et doublons")
    lines.append(f"- Lignes : {len(df)}")
    lines.append(f"- Colonnes : {df.shape[1]}")
    lines.append(f"- Doublons : {int(df.duplicated().sum())}")
    lines.append("")

    lines.append("## Valeurs manquantes par variable")
    for col, count in df.isna().sum().items():
        if count:
            lines.append(f"- {col} : {int(count)}")
    lines.append("")

    lines.append("## Variables constantes")
    constants = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    lines.append(f"- {', '.join(constants) if constants else 'aucune'}")
    lines.append("")

    lines.append("## Valeurs aberrantes (règle de Tukey)")
    salaire = pd.to_numeric(df["salaire"], errors="coerce")
    lines.append(f"- salaire : {int(outlier_mask(salaire).sum())} observation(s)")
    lines.append("")

    lines.append("## Corrélation de Pearson âge et salaire (paires complètes)")
    pair = df[["age", "salaire"]].apply(pd.to_numeric, errors="coerce").dropna()
    res = bv.pearson_test(pair["age"].to_numpy(float), pair["salaire"].to_numpy(float))
    lines.append(f"- Observations : {len(pair)}")
    lines.append(f"- r = {res['r']:.4f}, p-value = {res['p']:.4f}")
    lines.append("")

    lines.append("## Khi-deux sexe × région")
    table, n_missing = bv.prepare_contingency(df, "sexe", "region")
    chi = bv.chi2_analysis(table)
    lines.append(f"- Khi-deux = {chi['chi2']:.4f}, ddl = {chi['ddl']}, p-value = {chi['p']:.4f}")
    lines.append(f"- V de Cramér = {chi['V']:.4f}")
    lines.append(f"- Observations exclues (valeur manquante) : {n_missing}")
    lines.append("")

    lines.append("## ANOVA et Kruskal-Wallis : salaire selon le niveau d'étude")
    sub, excluded, _ = bv.prepare_groups(df, "salaire", "niveau_etude")
    tests = bv.group_tests(sub)
    lines.append(f"- ANOVA : F = {tests['anova']['statistique']:.4f}, p-value = {tests['anova']['p']:.6f}")
    lines.append(f"- Kruskal-Wallis : H = {tests['kruskal']['statistique']:.4f}, p-value = {tests['kruskal']['p']:.6f}")
    lines.append("")

    lines.append("## Normalité de Shapiro-Wilk sur le salaire")
    shapiro = uv.shapiro_test(uv.numeric_values(df["salaire"]))
    lines.append(f"- W = {shapiro['Valeur de la statistique']:.4f}, p-value = {shapiro['p-value']:.6f}, "
                 f"décision : {shapiro['Décision']}")
    lines.append("")

    lines.append("## Types détectés")
    for col in df.columns:
        lines.append(f"- {col} : {types[col]}")

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Résultats écrits dans {OUTPUT}")


if __name__ == "__main__":
    main()