"""Analyse bivariée : l'analyse s'adapte automatiquement au type des deux variables choisies."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import bivariate as bv
from modules import bivariate_charts as bc
from modules.profiling import BOOLEAN, CATEGORICAL, NUMERIC
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, require_dataset, sidebar_info

KIND_LABELS = {
    bv.NUM_NUM: "Numérique × numérique",
    bv.CAT_CAT: "Catégorielle × catégorielle",
    bv.MIXED: "Numérique × catégorielle",
}


def fmt_p(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return "< 0,0001" if value < 0.0001 else f"{value:.4f}"


def fmt_num(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def fmt_ci(low: float, high: float) -> str:
    if np.isnan(low) or np.isnan(high):
        return "—"
    return f"[{low:.3f} ; {high:.3f}]"


def significance_message(p: float, label: str) -> None:
    if p < bv.ALPHA:
        st.success(f"{label} : hypothèse nulle rejetée au seuil de 5 % (p = {fmt_p(p)}).")
    else:
        st.info(f"{label} : hypothèse nulle non rejetée au seuil de 5 % (p = {fmt_p(p)}).")


# ----- Numérique × numérique -----

def render_num_num(df: pd.DataFrame, x: str, y: str, numeric_cols: list[str]) -> None:
    try:
        complete, info = bv.clean_numeric_pair(df, x, y)
    except bv.BivariateError as exc:
        st.error(str(exc))
        return

    st.subheader("1. Valeurs manquantes")
    st.write(
        f"Observations : **{info['total']}** · utilisées : **{info['utilisees']}** · exclues : "
        f"**{info['exclues']}** (manquantes en X : {info['manquantes_x']}, en Y : {info['manquantes_y']})."
    )
    st.plotly_chart(bc.missing_pattern_figure(df, [x, y]), key="biv_missing_nn")

    xs = complete[x].to_numpy(dtype=float)
    ys = complete[y].to_numpy(dtype=float)
    pearson = bv.pearson_test(xs, ys)
    spearman = bv.spearman_test(xs, ys)
    reg = bv.linear_regression(xs, ys)
    lowess_curve = bv.loess_curve(xs, ys)
    atyp = bv.atypical_mask(complete, x, y, reg)

    st.subheader("2. Nuage de points, régression et LOWESS")
    st.plotly_chart(
        bc.scatter_figure(complete, x, y, reg["intercept"], reg["pente"], lowess_curve, atyp),
        key="biv_scatter",
    )
    if lowess_curve is None:
        st.caption("La courbe LOWESS n'est pas affichée : effectif insuffisant.")
    else:
        st.caption(
            "LOWESS : version robuste du LOESS. Elle suit la tendance locale sans supposer de forme linéaire."
        )

    st.subheader("3. Coefficients de corrélation et test statistique")
    table = pd.DataFrame([
        {
            "Coefficient": "Pearson (r)",
            "Valeur": fmt_num(pearson["r"]),
            "Statistique de test": f"t = {pearson['t']:.3f}",
            "ddl": pearson["ddl"],
            "p-value": fmt_p(pearson["p"]),
            "IC 95 %": fmt_ci(pearson["ic_bas"], pearson["ic_haut"]),
        },
        {
            "Coefficient": "Spearman (ρ)",
            "Valeur": fmt_num(spearman["rho"]),
            "Statistique de test": "—",
            "ddl": "—",
            "p-value": fmt_p(spearman["p"]),
            "IC 95 %": "—",
        },
    ])
    st.dataframe(table, hide_index=True)

    st.markdown(
        f"**Intensité et direction (Pearson)** : relation **{bv.interpret_strength(pearson['r'])}** et "
        f"**{bv.interpret_direction(pearson['r'])}**. Le carré du coefficient ({pearson['r'] ** 2:.3f}) "
        "indique la part de variance que les deux variables partagent linéairement."
    )
    significance_message(pearson["p"], "Test de corrélation de Pearson")
    if abs(pearson["r"] - spearman["rho"]) > 0.2:
        st.caption(
            "Écart notable entre Pearson et Spearman : la relation peut être monotone sans être linéaire, "
            "ou être influencée par des valeurs atypiques."
        )
    st.caption("Une corrélation ne démontre pas un lien de cause à effet.")

    st.subheader("4. Régression linéaire simple")
    st.write(f"Équation estimée : **{y} = {reg['intercept']:.4f} + {reg['pente']:.4f} × {x}**")
    low, high = reg["ic_pente"]
    st.write(
        f"R² = {reg['r2']:.4f} · p-value de la pente = {fmt_p(reg['p_pente'])} · "
        f"IC 95 % de la pente : [{low:.4f} ; {high:.4f}]"
    )
    st.caption(
        f"Lecture : lorsque {x} augmente d'une unité, {y} varie en moyenne de {reg['pente']:.4f} unité(s). "
        "Cette relation décrit une association et n'établit pas de lien causal."
    )

    st.subheader("5. Matrice de corrélation")
    method = st.radio(
        "Coefficient",
        ["pearson", "spearman"],
        format_func=lambda m: "Pearson" if m == "pearson" else "Spearman",
        horizontal=True,
        key="biv_corr_method",
    )
    chosen = st.multiselect(
        "Variables numériques de la matrice",
        numeric_cols,
        default=numeric_cols[:6],
        key="biv_corr_vars",
    )
    if len(chosen) >= 2:
        corr, pvals = bv.correlation_matrices(df, chosen, method)
        st.plotly_chart(
            bc.correlation_heatmap(corr, f"Matrice de corrélation ({'Pearson' if method == 'pearson' else 'Spearman'})"),
            key="biv_corr_heat",
        )
        st.markdown("**p-values de chaque paire de variables**")
        st.dataframe(pvals.round(4))
    else:
        st.info("Sélectionnez au moins deux variables pour afficher la matrice.")

    st.subheader("6. Observations atypiques")
    n_atyp = int(atyp.sum())
    if n_atyp == 0:
        st.success("Aucune observation atypique détectée (bornes de Tukey, résidus studentisés, levier).")
    else:
        st.warning(
            f"{n_atyp} observation(s) atypique(s) détectée(s). Elles peuvent influencer fortement la corrélation "
            "et la droite de régression. Vérifiez-les avant de conclure."
        )
        stud = pd.Series(reg["residus_studentises"], index=complete.index)
        details = complete.loc[atyp, [x, y]].copy()
        details["Résidu studentisé"] = stud[atyp].round(3)
        st.dataframe(details)


# ----- Numérique × catégorielle -----

def render_num_cat(df: pd.DataFrame, num: str, cat: str) -> None:
    try:
        sub, excluded, n_missing = bv.prepare_groups(df, num, cat)
    except bv.BivariateError as exc:
        st.error(str(exc))
        return

    if excluded:
        st.caption(
            f"Groupes exclus car trop petits (moins de {bv.MIN_GROUP_SIZE} observations) : {', '.join(excluded)}."
        )
    if n_missing:
        st.caption(f"{n_missing} observation(s) exclue(s) pour valeur manquante.")
    st.plotly_chart(bc.missing_pattern_figure(df, [num, cat]), key="biv_missing_nc")

    st.subheader("1. Statistiques descriptives par groupe")
    st.dataframe(bv.group_descriptives(sub).round(3), hide_index=True)

    st.subheader("2. Boxplots et diagrammes en violon")
    c1, c2 = st.columns(2)
    c1.plotly_chart(bc.boxplot_by_group(sub, f"{num} selon {cat}"), key="biv_box")
    c2.plotly_chart(bc.violin_by_group(sub, f"{num} selon {cat}"), key="biv_violin")

    st.subheader("3. Conditions d'application des tests")
    assumptions = bv.check_assumptions(sub)
    counts = sub["groupe"].value_counts()
    normality_rows = [
        {
            "Groupe": name,
            "Effectif": int(counts[name]),
            "p-value Shapiro-Wilk": "—" if p is None else fmt_p(p),
        }
        for name, p in assumptions["normalite"].items()
    ]
    st.dataframe(pd.DataFrame(normality_rows), hide_index=True)
    st.write(f"p-value du test de Levene (égalité des variances) : **{fmt_p(assumptions['levene_p'])}**")

    if assumptions["normalite_ok"] is True:
        st.success("Normalité acceptée dans tous les groupes testés.")
    elif assumptions["normalite_ok"] is False:
        st.warning("Au moins un groupe s'écarte de la normalité : les tests paramétriques sont moins fiables.")
    else:
        st.info("La normalité ne peut pas être testée (effectifs ou variances insuffisants).")

    if assumptions["homogeneite_ok"] is True:
        st.success("Les variances sont homogènes entre groupes.")
    elif assumptions["homogeneite_ok"] is False:
        st.warning("Les variances diffèrent entre groupes : préférez le test de Welch ou Kruskal-Wallis.")
    else:
        st.info("L'homogénéité des variances ne peut pas être testée.")

    if assumptions["petits_groupes"]:
        st.warning(
            f"Groupes de moins de {bv.RECOMMENDED_GROUP_SIZE} observations : {', '.join(assumptions['petits_groupes'])}. "
            "Les conclusions sur ces groupes sont peu fiables."
        )

    st.subheader("4. Comparaison des moyennes et des médianes")
    means = sub.groupby("groupe")["valeur"].mean().sort_values(ascending=False)
    medians = sub.groupby("groupe")["valeur"].median().sort_values(ascending=False)
    st.write(
        f"Moyenne la plus élevée : **{means.index[0]}** ({means.iloc[0]:.3f}), la plus basse : "
        f"**{means.index[-1]}** ({means.iloc[-1]:.3f}). Médiane la plus élevée : **{medians.index[0]}** "
        f"({medians.iloc[0]:.3f}), la plus basse : **{medians.index[-1]}** ({medians.iloc[-1]:.3f})."
    )
    if (means.index[0] != medians.index[0]) or (means.index[-1] != medians.index[-1]):
        st.caption("Le classement des groupes diffère selon la moyenne et la médiane : signe d'une distribution asymétrique ou de valeurs atypiques.")

    tests = bv.group_tests(sub)
    k = sub["groupe"].nunique()
    key = bv.recommend_test(assumptions, k)
    rows = []
    for test_key, t in tests.items():
        effect = "—" if t["taille_effet"] is None else f"{t['nom_effet']} = {t['taille_effet']:.3f}"
        rows.append({
            "Test": t["nom"],
            "Hypothèse nulle": "Moyennes égales" if test_key in ("anova", "welch") else "Distributions identiques",
            "Statistique": f"{t['nom_statistique']} = {t['statistique']:.3f}",
            "ddl": t["ddl"],
            "p-value": fmt_p(t["p"]),
            "Taille d'effet": effect,
            "Recommandé": "oui" if test_key == key else "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.info(
        f"Test recommandé : **{tests[key]['nom']}**. "
        + ("Les conditions paramétriques sont acceptées." if key != "kruskal"
           else "Les conditions paramétriques ne sont pas remplies : le test non paramétrique est retenu.")
    )
    significance_message(tests[key]["p"], tests[key]["nom"])

    st.subheader("5. Tests post-hoc")
    if k < 3:
        st.info("Les comparaisons deux à deux ne sont utiles qu'à partir de trois groupes.")
    elif key == "anova" and tests["anova"]["p"] < bv.ALPHA:
        st.markdown("**Test de Tukey HSD** (comparaisons deux à deux, correction intégrée)")
        st.dataframe(bv.posthoc_tukey(sub), hide_index=True)
    elif key == "kruskal" and tests["kruskal"]["p"] < bv.ALPHA:
        st.markdown("**Mann-Whitney deux à deux avec correction de Bonferroni**")
        st.dataframe(bv.posthoc_mannwhitney(sub), hide_index=True)
    else:
        st.info("Le test global n'est pas significatif : aucune comparaison deux à deux n'est nécessaire.")

    st.subheader("6. Limites de la conclusion")
    st.caption(
        "Un test significatif indique qu'au moins un groupe diffère, sans préciser lequel : utilisez le post-hoc. "
        "Une différence peut être statistiquement significative sans être importante en pratique : regardez la taille d'effet. "
        "Les tests comparent des groupes, ils n'expliquent pas pourquoi ces groupes diffèrent."
    )


# ----- Catégorielle × catégorielle -----

def render_cat_cat(df: pd.DataFrame, x: str, y: str) -> None:
    try:
        table, n_missing = bv.prepare_contingency(df, x, y)
    except bv.BivariateError as exc:
        st.error(str(exc))
        return

    if n_missing:
        st.caption(f"{n_missing} observation(s) exclue(s) pour valeur manquante.")
    st.plotly_chart(bc.missing_pattern_figure(df, [x, y]), key="biv_missing_cc")

    st.subheader("1. Tableau de contingence et fréquences")
    freqs = bv.frequency_tables(table)
    tab_abs, tab_tot, tab_row, tab_col = st.tabs(
        ["Effectifs", "% du total", f"% par ligne ({x})", f"% par colonne ({y})"]
    )
    with tab_abs:
        with_totals = table.copy()
        with_totals["Total"] = table.sum(axis=1)
        with_totals.loc["Total"] = with_totals.sum()
        st.dataframe(with_totals)
    with tab_tot:
        st.dataframe(freqs["pct_total"].round(2))
    with tab_row:
        st.dataframe(freqs["pct_ligne"].round(2))
    with tab_col:
        st.dataframe(freqs["pct_colonne"].round(2))

    st.subheader("2. Test du khi-deux d'indépendance")
    st.markdown(
        f"**Hypothèse nulle (H0)** : « {x} » et « {y} » sont indépendantes. "
        "**Hypothèse alternative (H1)** : il existe une dépendance entre elles."
    )
    chi = bv.chi2_analysis(table)
    st.write(
        f"Statistique du khi-deux : **{chi['chi2']:.3f}** · ddl : **{chi['ddl']}** "
        f"(= (lignes − 1) × (colonnes − 1)) · p-value : **{fmt_p(chi['p'])}**"
    )
    reliable = bv.chi2_is_reliable(chi)
    if reliable:
        st.success(
            f"Conditions remplies : {chi['cases_faibles_pct']:.1f} % des cases ont un effectif théorique inférieur à 5."
        )
    else:
        st.warning(
            f"Conditions non remplies : {chi['cases_faibles_pct']:.1f} % des cases ont un effectif théorique inférieur à 5 "
            f"(minimum : {chi['effectif_theorique_min']:.2f}). Le khi-deux est peu fiable : regardez le test exact ci-dessous."
        )
    significance_message(chi["p"], "Test du khi-deux")

    with st.expander("Effectifs théoriques et résidus de Pearson"):
        st.markdown("**Effectifs théoriques sous l'indépendance**")
        st.dataframe(chi["attendu"].round(2))
        st.markdown(
            "**Résidus de Pearson** : une valeur supérieure à 2 en valeur absolue indique une cellule "
            "nettement plus (positif) ou moins (négatif) fréquente que sous l'indépendance."
        )
        st.dataframe(chi["residus"].round(2))

    st.subheader("3. Test exact")
    exact = bv.exact_test(table)
    st.write(
        f"Méthode : **{exact['methode']}** · {exact['nom_statistique']} = **{exact['statistique']:.3f}** · "
        f"p-value : **{fmt_p(exact['p'])}**"
    )
    if table.shape == (2, 2):
        st.caption("Pour un tableau 2 × 2, le test de Fisher est exact et adapté quel que soit l'effectif.")
    else:
        st.caption(
            "SciPy ne fournit pas le test de Fisher pour les tableaux plus grands que 2 × 2 : "
            "la p-value est estimée par permutations."
        )
    if not reliable:
        st.info("Le khi-deux n'étant pas fiable ici, retenez la p-value du test exact.")

    st.subheader("4. Mesure d'association : V de Cramér")
    st.write(
        f"V de Cramér = **{fmt_num(chi['V'], 3)}** : association **{bv.interpret_cramer(chi['V'])}**."
    )
    st.caption(
        "V varie de 0 (aucune association) à 1 (association parfaite). Il se lit à la lumière du nombre de modalités : "
        "les seuils 0,1 / 0,3 / 0,5 sont indicatifs."
    )

    st.subheader("5. Diagramme en mosaïque")
    st.plotly_chart(
        bc.mosaic_figure(table, chi["attendu"], f"Mosaïque : {x} × {y}"),
        key="biv_mosaic",
    )
    st.caption(
        "Largeur de chaque colonne = effectif de la modalité en colonnes. Couleur : rouge = plus fréquent que "
        "sous l'indépendance, bleu = moins fréquent. Survolez une case pour voir son effectif et son résidu."
    )

    st.subheader("6. Limites de la conclusion")
    st.caption(
        "Le khi-deux indique une dépendance, pas son sens ni sa cause. Des effectifs très importants rendent "
        "presque tout significatif : privilégiez alors le V de Cramér et les résidus."
    )


# ----- Mise en page -----

load_css()
sidebar_info()
require_dataset()

st.title("⚖️ Analyse bivariée")
st.caption("Choisissez deux variables : l'analyse s'adapte automatiquement à leurs types.")

df = get_working_df()
types, _ = cached_profile(df)
candidates = [c for c in df.columns if types[c] in (NUMERIC, CATEGORICAL, BOOLEAN)]

if len(candidates) < 2:
    st.info("Il faut au moins deux variables numériques ou catégorielles dans votre fichier.")
    st.stop()

c1, c2 = st.columns(2)
x_var = c1.selectbox("Variable X", candidates, index=0, key="biv_x")
y_var = c2.selectbox("Variable Y", candidates, index=1, key="biv_y")

try:
    kind = bv.pair_kind(types, x_var, y_var)
except bv.BivariateError as exc:
    st.error(str(exc))
    st.stop()

st.info(f"Type d'analyse détecté : **{KIND_LABELS[kind]}**")

if kind == bv.NUM_NUM:
    numeric_cols = [c for c in df.columns if types[c] == NUMERIC]
    render_num_num(df, x_var, y_var, numeric_cols)
elif kind == bv.CAT_CAT:
    render_cat_cat(df, x_var, y_var)
else:
    num_var, cat_var = bv.split_mixed(types, x_var, y_var)
    st.caption(f"Variable numérique analysée : « {num_var} » · variable de groupes : « {cat_var} ».")
    render_num_cat(df, num_var, cat_var)