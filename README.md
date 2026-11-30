# StatLab : analyse statistique et modélisation

De l'exploration statistique au Machine Learning et au Deep Learning, sans écrire de code.

StatLab est une application Streamlit qui regroupe l'analyse statistique univariée et bivariée, les analyses factorielles (ACP, AFC, ACM), les régressions, le Machine Learning, le Deep Learning, un assistant IA et l'export de rapports.

## Prérequis

- Windows 10 ou 11, Python 3.11, VS Code.
- Environ 3 Go d'espace libre (TensorFlow est volumineux).
- Facultatif : Ollama, pour un assistant basé sur un modèle local. Sans lui, l'assistant fonctionne en mode hors-ligne.

## Installation

Dans le terminal de VS Code, à la racine du projet :

```cmd
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement (stratégie de groupe), n'activez pas `.venv` : appelez toujours `.venv\Scripts\python.exe`, comme dans ce document.

Dépendances facultatives (export PNG et SHAP) :

```cmd
.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

## Données de test

```cmd
.venv\Scripts\python.exe data\generer_donnees_test.py
.venv\Scripts\python.exe data\generer_resultats_attendus.py
```

Le premier script crée deux fichiers synthétiques (`donnees_exemple.csv` et `donnees_exemple_virgule.csv`). Le second écrit `data/resultats_attendus.md`, avec les valeurs calculées par l'application. Comparez-les à ce que vous observez dans StatLab pour valider le fonctionnement.

## Lancement

```cmd
.venv\Scripts\python.exe -m streamlit run main.py
```

Importez `data\donnees_exemple.csv` depuis la page **Accueil**, puis parcourez les sections du menu latéral.

## Pages

| Section | Page | Contenu |
|---|---|---|
| Démarrer | Accueil | Importation CSV, Excel, SAS, JSON, Parquet ; contrôles de qualité ; parcours recommandé |
| Données | Tableau de bord | Dimensions, types, manquants, doublons, aberrations |
| Données | Qualité des données | Recherche, tri, pagination, diagnostics |
| Données | Nettoyage et préparation | Doublons, imputations, encodage, transformations, historique annulable |
| Statistiques | Analyse univariée | Statistiques, graphiques, tests de normalité, fréquences |
| Statistiques | Analyse bivariée | Routage automatique selon le type des deux variables |
| Statistiques | ACP | Valeurs propres, cercle des corrélations, carte des individus |
| Statistiques | AFC | Test du khi-deux, carte des modalités, profils |
| Statistiques | ACM | Inerties brute et corrigée (Benzécri), carte des modalités |
| Modèles | Régression linéaire | Coefficients, diagnostics, VIF, Cook, sélection de variables |
| Modèles | Régression logistique | Odds ratios, ROC, seuil de classification, calibration |
| Modèles | Machine Learning | Gradient Boosting, Random Forest, ElasticNet, validation croisée, SHAP facultatif |
| Modèles | Deep Learning | Réseau Keras configurable, arrêt anticipé, sauvegarde |
| Modèles | Comparaison globale | Protocole unique, sélection sur la validation, export, sauvegarde du modèle retenu |
| Assistant et rapport | Assistant IA | Questions sur les données et les notions ; mode hors-ligne ou Ollama |
| Assistant et rapport | Rapport et exports | CSV, Excel, graphiques HTML/PNG, rapport HTML et PDF |

## Tests

```cmd
.venv\Scripts\python.exe -m pytest
```

Les tests couvrent les calculs, les pipelines, les erreurs, la sécurité et la cohérence des résultats. Quelques avertissements de dépréciation de bibliothèques sont normaux.

## Gestion des erreurs

Les erreurs sont présentées en français avec une solution. Les traces techniques sont écrites dans `logs/application.log`, jamais affichées. Les erreurs métier (format de fichier, classes insuffisantes, hypothèses non remplies, convergence) sont affichées directement avec leur explication.

## Sécurité et confidentialité

- Aucune formule saisie par l'utilisateur n'est exécutée : les formules sont analysées puis calculées par un parseur restreint. `eval` et `exec` ne sont pas utilisés (contrôlé par un test).
- Les jeux de données ne sont jamais journalisés.
- Les clés API se trouvent dans `.streamlit/secrets.toml` (non versionné) ou dans des variables d'environnement.
- Avec Ollama, aucune donnée ne quitte la machine. Avec un fournisseur externe, seuls des résumés calculés sont transmis, et seulement après confirmation.
- Les modèles Keras et joblib sont des fichiers exécutables au sens large : chargez uniquement ceux créés par l'application.

## Limites connues

- L'application est conçue pour un usage local, mono-utilisateur. Les caches Streamlit sont partagés par le serveur : ne la déployez pas telle quelle en multi-utilisateurs.
- Les calculs longs (ACM sur de grands jeux, réseaux de neurones, comparaison globale) peuvent prendre plusieurs minutes.
- Les résultats des régressions statistiques ne sont pas conservés entre les pages : ils n'apparaissent pas dans le rapport.
- Le PDF utilise une police standard : les symboles hors Latin-1 peuvent s'afficher incorrectement.
- Le clustering n'est pas encore implémenté.

## Dépannage

- **Script bloqué par une stratégie de groupe** : utilisez `.venv\Scripts\python.exe` au lieu d'activer `.venv`.
- **Module introuvable** : vérifiez la présence des fichiers `__init__.py` dans les dossiers de packages.
- **Ollama indisponible** : utilisez le mode hors-ligne, ou installez Ollama si votre poste l'autorise.
- **Installation de TensorFlow échouée** : vérifiez la version de Python (3.11) et l'espace disque. Sans TensorFlow, les autres pages fonctionnent et le réseau de neurones est exclu de la comparaison.
- **PNG indisponible** : installez kaleido (voir `requirements-optional.txt`).

## Structure

- `main.py` : point d'entrée, navigation et thème.
- `pages/` : pages de l'interface (`00_Accueil.py` à `15_Rapport_et_export.py`).
- `modules/` : calculs statistiques et modèles, sans dépendance à Streamlit.
- `utils/` : composants d'interface, caches, journalisation, contrôles et messages d'erreur.
- `assets/style.css` : thème visuel.
- `tests/` : tests unitaires, dont sécurité et robustesse.
- `data/` : générateur de données de test et résultats attendus.
