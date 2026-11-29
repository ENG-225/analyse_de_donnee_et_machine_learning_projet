"""Base documentaire initiale : définitions statistiques et techniques, avec recherche lexicale (RAG simple).

Chaque entrée indique sa source. Les réponses qui s'appuient sur une entrée doivent l'afficher.
"""
from __future__ import annotations

import re
import unicodedata

SOURCE = "Glossaire interne de l'application"

ENTRIES = [
    {
        "id": "p_value", "term": "p-value", "aliases": ["p value", "pvalue", "valeur p", "significativite", "seuil de significativite"],
        "simple": "La probabilité d'obtenir un résultat au moins aussi extrême que celui observé, si l'hypothèse nulle était vraie.",
        "technical": "p = P(statistique au moins aussi extrême | H0). On la compare au seuil α, généralement 5 %.",
        "example": "Une corrélation avec p = 0,03 est significative au seuil de 5 % : on rejette H0 d'absence de corrélation.",
        "formula": "p = P(T ≥ t_obs | H0)",
        "errors": ["La p-value n'est pas la probabilité que H0 soit vraie.", "Une p-value non significative ne prouve pas l'absence d'effet.", "Une p-value très petite ne mesure pas l'importance pratique de l'effet."],
        "source": SOURCE,
    },
    {
        "id": "intervalle_confiance", "term": "intervalle de confiance", "aliases": ["ic 95", "intervalle de confiance", "ic"],
        "simple": "Une plage de valeurs plausibles pour un paramètre inconnu, calculée à partir de l'échantillon.",
        "technical": "Pour un niveau de 95 %, la procédure produit des intervalles qui contiennent la vraie valeur dans environ 95 % des échantillons répétés.",
        "example": "Un coefficient de 0,8 avec IC 95 % [0,3 ; 1,3] est plausible entre 0,3 et 1,3, sans certitude sur la valeur exacte.",
        "formula": "IC = estimation ± t_(α/2) × erreur standard",
        "errors": ["Il n'y a pas 95 % de probabilité que la vraie valeur soit dans un intervalle donné."],
        "source": SOURCE,
    },
    {
        "id": "hypothese_nulle", "term": "hypothèse nulle", "aliases": ["h0", "hypothese alternative", "hypothese nulle"],
        "simple": "L'hypothèse de référence, généralement « pas d'effet » ou « pas de différence ». Le test mesure si les données la contredisent.",
        "technical": "H0 est opposée à l'hypothèse alternative H1. Un test rejette ou ne rejette pas H0 ; il ne l'accepte jamais formellement.",
        "example": "H0 : les moyennes de trois groupes sont égales. H1 : au moins une moyenne diffère.",
        "formula": "",
        "errors": ["Ne pas rejeter H0 n'est pas la même chose que la démontrer."],
        "source": SOURCE,
    },
    {
        "id": "khi_deux", "term": "test du khi-deux", "aliases": ["chi2", "chi-deux", "khi2", "independance", "contingence"],
        "simple": "Un test qui vérifie si deux variables catégorielles sont indépendantes, en comparant effectifs observés et attendus.",
        "technical": "Statistique de test : somme sur les cases de (O − E)² / E, comparée à une loi du khi-deux de degrés de liberté (lignes − 1) × (colonnes − 1).",
        "example": "Si les effectifs observés d'une région et d'un niveau de revenu s'écartent fortement de ceux attendus sous l'indépendance, le test signale une dépendance.",
        "formula": "χ² = Σ (O − E)² / E",
        "errors": ["Le test est peu fiable si plus de 20 % des cases ont un effectif théorique inférieur à 5.", "Un résultat significatif ne donne ni le sens ni la force de la liaison : utilisez le V de Cramér."],
        "source": SOURCE,
    },
    {
        "id": "v_cramer", "term": "V de Cramér", "aliases": ["cramer", "v de cramer"],
        "simple": "Une mesure de la force de l'association entre deux variables catégorielles, entre 0 (aucune) et 1 (parfaite).",
        "technical": "V = √(χ² / (n × (min(r, c) − 1))), où r et c sont le nombre de lignes et de colonnes.",
        "example": "V = 0,12 indique une association faible, même si le test est significatif sur un grand effectif.",
        "formula": "V = √(χ² / (n × (min(r, c) − 1)))",
        "errors": ["Les seuils 0,1 / 0,3 / 0,5 sont indicatifs et dépendent du nombre de modalités."],
        "source": SOURCE,
    },
    {
        "id": "correlation", "term": "corrélation de Pearson et de Spearman", "aliases": ["correlation", "pearson", "spearman", "covariance", "coefficient de correlation"],
        "simple": "Un nombre entre −1 et 1 qui indique si deux variables évoluent ensemble. Pearson mesure une relation linéaire, Spearman une relation monotone sur les rangs.",
        "technical": "r = cov(X, Y) / (σX × σY). Spearman est la corrélation de Pearson calculée sur les rangs.",
        "example": "r = 0,7 : les deux variables tendent à augmenter ensemble dans l'échantillon. Cela ne démontre pas une relation causale.",
        "formula": "r = cov(X, Y) / (σX σY)",
        "errors": ["Corrélation ne signifie pas causalité.", "Pearson est sensible aux valeurs aberrantes : comparez-le à Spearman."],
        "source": SOURCE,
    },
    {
        "id": "anova_kruskal", "term": "ANOVA et Kruskal-Wallis", "aliases": ["anova", "kruskal", "kruskal-wallis", "test de student", "student", "comparaison de groupes"],
        "simple": "Des tests qui comparent une variable numérique entre plusieurs groupes. L'ANOVA compare les moyennes, Kruskal-Wallis compare les rangs.",
        "technical": "L'ANOVA suppose une normalité approximative et des variances homogènes. Kruskal-Wallis ne suppose pas la normalité.",
        "example": "Comparer le salaire entre trois régions : si les conditions sont réunies, ANOVA ; sinon, Kruskal-Wallis.",
        "formula": "F = (variance inter-groupes) / (variance intra-groupes)",
        "errors": ["Un test global significatif ne dit pas quel groupe diffère : utilisez un test post-hoc.", "Une différence significative peut être faible en pratique : regardez la taille d'effet."],
        "source": SOURCE,
    },
    {
        "id": "asymetrie_aplatissement", "term": "asymétrie et aplatissement", "aliases": ["asymetrie", "skewness", "aplatissement", "kurtosis", "distribution"],
        "simple": "L'asymétrie indique si la distribution penche vers les valeurs faibles ou élevées. L'aplatissement indique si elle est plus pointue ou plus aplatie qu'une loi normale.",
        "technical": "Asymétrie positive : queue vers les valeurs élevées. Aplatissement en excès : 0 pour une loi normale.",
        "example": "Un salaire dont la moyenne dépasse nettement la médiane présente généralement une asymétrie positive.",
        "formula": "asymétrie = E[(X − μ)³] / σ³",
        "errors": ["Une moyenne différente de la médiane signale une asymétrie, pas forcément une erreur de données."],
        "source": SOURCE,
    },
    {
        "id": "valeurs_aberrantes", "term": "valeurs aberrantes", "aliases": ["outlier", "aberrante", "aberrantes", "tukey", "iqr", "extreme"],
        "simple": "Des observations très éloignées de la majorité des autres valeurs.",
        "technical": "Règle de Tukey : une valeur est signalée si elle est hors de [Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR].",
        "example": "Un salaire de 9 000 000 dans une série centrée autour de 450 000 est signalé par la règle de Tukey.",
        "formula": "IQR = Q3 − Q1",
        "errors": ["Une valeur signalée n'est pas automatiquement fausse : vérifiez-la avant de la supprimer."],
        "source": SOURCE,
    },
    {
        "id": "vif", "term": "multicolinéarité et VIF", "aliases": ["vif", "multicolinearite", "colinearite", "facteur d'inflation"],
        "simple": "Une situation où des variables explicatives sont fortement liées entre elles, ce qui rend les coefficients instables.",
        "technical": "VIF_j = 1 / (1 − R²_j), où R²_j est le R² de la régression de la variable j sur les autres explicatives.",
        "example": "Un VIF de 12 signifie que la variance du coefficient est multipliée par 12 à cause des autres variables.",
        "formula": "VIF_j = 1 / (1 − R²_j)",
        "errors": ["Un VIF élevé n'invalide pas la prédiction, mais rend l'interprétation des coefficients fragile."],
        "source": SOURCE,
    },
    {
        "id": "r2_ajuste", "term": "R² et R² ajusté", "aliases": ["r2", "r²", "r2 ajuste", "coefficient de determination"],
        "simple": "Le R² est la part de la variance de la cible expliquée par le modèle. Le R² ajusté pénalise l'ajout de variables inutiles.",
        "technical": "R²_ajusté = 1 − (1 − R²) × (n − 1) / (n − p − 1), où p est le nombre de variables explicatives.",
        "example": "Ajouter une variable au hasard augmente toujours le R², mais peut diminuer le R² ajusté.",
        "formula": "R²_ajusté = 1 − (1 − R²)(n − 1)/(n − p − 1)",
        "errors": ["Un R² élevé ne garantit pas une bonne prédiction hors échantillon.", "Un R² faible n'empêche pas un effet significatif."],
        "source": SOURCE,
    },
    {
        "id": "distance_cook", "term": "distance de Cook", "aliases": ["cook", "observation influente", "influence"],
        "simple": "Une mesure de l'influence d'une observation sur l'ensemble des coefficients d'une régression.",
        "technical": "D_i = (e_i² / (p × s²)) × (h_ii / (1 − h_ii)²). Le seuil usuel est 4 / n.",
        "example": "Une observation dont la distance dépasse 4 / n mérite une vérification avant d'être conservée.",
        "formula": "D_i = (e_i² / (p s²)) × h_ii / (1 − h_ii)²",
        "errors": ["Une observation influente n'est pas forcément fausse : elle doit être vérifiée et justifiée."],
        "source": SOURCE,
    },
    {
        "id": "odds_ratio", "term": "coefficients et odds ratios", "aliases": ["odds", "odds ratio", "rapport de cotes", "regression logistique", "logit"],
        "simple": "L'odds ratio indique comment les chances (cote) d'être positif changent quand une variable augmente d'une unité.",
        "technical": "Dans une régression logistique, OR = exp(β). Un OR supérieur à 1 augmente les chances, inférieur à 1 les diminue.",
        "example": "Un OR de 1,5 signifie que les chances sont multipliées par 1,5 pour une unité de plus, toutes choses égales par ailleurs.",
        "formula": "OR = exp(β)",
        "errors": ["Un odds ratio n'est pas une probabilité.", "Un OR élevé ne prouve pas une cause."],
        "source": SOURCE,
    },
    {
        "id": "surapprentissage", "term": "surapprentissage et sous-apprentissage", "aliases": ["overfitting", "surapprentissage", "underfitting", "sous-apprentissage", "biais variance", "biais et variance", "generalisation"],
        "simple": "Surapprentissage : le modèle mémorise l'entraînement et généralise mal. Sous-apprentissage : il est trop simple pour capter la structure des données.",
        "technical": "Un écart important entre la performance d'entraînement et celle de validation est un signe de surapprentissage. Un biais élevé est associé au sous-apprentissage, une variance élevée au surapprentissage.",
        "example": "Un réseau dont la perte d'entraînement baisse pendant que la perte de validation remonte est en surapprentissage.",
        "formula": "",
        "errors": ["Un score élevé sur l'entraînement ne prouve rien sur les nouvelles données."],
        "source": SOURCE,
    },
    {
        "id": "validation_croisee", "term": "validation croisée", "aliases": ["cross validation", "validation croisee", "k-fold", "kfold", "plis"],
        "simple": "Une méthode qui découpe les données en K parties pour évaluer le modèle K fois, chaque partie servant tour à tour de validation.",
        "technical": "La métrique moyenne sur les K plis estime la performance de généralisation. Les transformations doivent être apprises à l'intérieur de chaque pli.",
        "example": "Avec K = 5, le modèle est entraîné cinq fois sur 80 % des données et évalué sur les 20 % restants.",
        "formula": "",
        "errors": ["Ne pas réappliquer le prétraitement dans chaque pli crée une fuite de données."],
        "source": SOURCE,
    },
    {
        "id": "fuite_donnees", "term": "fuite de données", "aliases": ["data leakage", "fuite", "fuite de donnees"],
        "simple": "Une situation où le modèle utilise, pendant l'entraînement, une information qu'il ne devrait pas connaître, ce qui gonfle artificiellement ses performances.",
        "technical": "Exemples : imputation ou normalisation calculées sur l'ensemble des données, ou variable qui contient déjà la réponse.",
        "example": "Calculer la moyenne de normalisation sur tout le jeu de données avant le découpage est une fuite.",
        "formula": "",
        "errors": ["Une performance de test trop belle doit toujours être vérifiée pour détecter une fuite."],
        "source": SOURCE,
    },
    {
        "id": "regularisation", "term": "régularisation L1 et L2", "aliases": ["l1", "l2", "lasso", "ridge", "elasticnet", "regularisation"],
        "simple": "Des pénalités qui limitent la taille des coefficients. L1 peut annuler des coefficients, L2 les réduit sans les annuler.",
        "technical": "Régression pénalisée : minimise l'erreur + α × (ρ × |β| + (1 − ρ) × β² / 2) pour ElasticNet.",
        "example": "Lasso (L1) peut sélectionner des variables en annulant certains coefficients.",
        "formula": "min Σ(y − Xβ)² + α (ρ‖β‖₁ + (1 − ρ)‖β‖₂² / 2)",
        "errors": ["Les variables doivent être standardisées avant la régularisation, sinon la pénalité dépend des unités."],
        "source": SOURCE,
    },
    {
        "id": "early_stopping", "term": "arrêt anticipé", "aliases": ["early stopping", "arret anticipe", "patience"],
        "simple": "L'entraînement d'un réseau de neurones s'arrête quand la performance de validation ne s'améliore plus pendant un certain nombre d'époques.",
        "technical": "Le paramètre patience fixe ce nombre d'époques. Les meilleurs poids sont restaurés à la fin.",
        "example": "Avec une patience de 10, l'entraînement s'arrête après 10 époques sans amélioration de la perte de validation.",
        "formula": "",
        "errors": ["Utiliser le jeu de test pour choisir l'arrêt fausse l'évaluation finale."],
        "source": SOURCE,
    },
]


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def search(question: str, k: int = 3) -> list[dict]:
    """Recherche lexicale : score = nombre de termes et alias présents dans la question."""
    query = normalize(question)
    scored = []
    for entry in ENTRIES:
        keys = [entry["term"]] + entry["aliases"]
        score = 0
        for key in keys:
            normalized = normalize(key)
            if normalized and re.search(rf"(?<!\w){re.escape(normalized)}(?!\w)", query):
                score += 1
        if score:
            scored.append((score, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:k]]