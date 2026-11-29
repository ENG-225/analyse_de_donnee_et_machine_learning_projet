"""Génère les jeux de données synthétiques de test. La graine est fixe : résultats reproductibles.

Usage : .venv\\Scripts\\python.exe data\\generer_donnees_test.py
Produit :
- donnees_exemple.csv          (séparateur « ; », encodage UTF-8 avec BOM)
- donnees_exemple_virgule.csv  (séparateur « , », pour tester la détection automatique)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 500
DATA_DIR = Path(__file__).resolve().parent


def generer_donnees(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, n).astype(float)
    niveau = rng.choice(["Primaire", "Secondaire", "Supérieur"], n, p=[0.2, 0.5, 0.3])
    salaire = rng.normal(450_000, 120_000, n).round(0) + (niveau == "Supérieur") * 150_000
    sexe = rng.choice(["Homme", "Femme"], n)
    region = rng.choice(["Abidjan", "Bouaké", "Yamoussoukro", "San-Pédro"], n, p=[0.5, 0.2, 0.15, 0.15])
    abonne = rng.choice(["oui", "non"], n)
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1500, n), unit="D")
    satisfaction = rng.choice(["faible", "moyenne", "élevée"], n, p=[0.3, 0.4, 0.3])

    # Cible binaire avec un signal réel (salaire et âge), pour tester les modèles de classification.
    score = (salaire - 450_000) / 120_000 * 0.9 + (age - 45) / 15 * 0.5 + rng.normal(0, 0.6, n)
    risque = (score > 0).astype(int)

    df = pd.DataFrame({
        "identifiant": np.arange(1, n + 1),
        "age": age,
        "salaire": salaire,
        "niveau_etude": niveau,
        "sexe": sexe,
        "region": region,
        "abonne": abonne,
        "date_inscription": dates.strftime("%d/%m/%Y"),
        "satisfaction": satisfaction,
        "risque_eleve": risque,
        "pays": "Côte d'Ivoire",  # variable constante : doit être signalée
    })
    # Valeurs manquantes contrôlées
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "salaire"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "region"] = np.nan
    # Valeurs aberrantes volontaires
    df.loc[rng.choice(n, 5, replace=False), "salaire"] = 9_000_000
    # Doublons volontaires
    return pd.concat([df, df.sample(10, random_state=seed)], ignore_index=True)


def main() -> None:
    df = generer_donnees()
    df.to_csv(DATA_DIR / "donnees_exemple.csv", sep=";", index=False, encoding="utf-8-sig")
    df.to_csv(DATA_DIR / "donnees_exemple_virgule.csv", sep=",", index=False, encoding="utf-8-sig")
    print(f"Fichiers créés dans {DATA_DIR} : {len(df)} lignes, {df.shape[1]} colonnes.")


if __name__ == "__main__":
    main()