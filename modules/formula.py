"""Création de variables à partir de formules arithmétiques, sans exécution de code arbitraire.

La formule est analysée avec le module ast, puis évaluée nœud par nœud avec des
opérations vectorisées pandas. Seuls les opérateurs et fonctions listés ci-dessous sont
acceptés. eval et exec ne sont jamais utilisés.

Exemples : « salaire / age », « log(salaire + 1) », « (taille - moyenne) ** 2 ».
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

MAX_FORMULA_LENGTH = 200
MAX_EXPONENT = 10

BINARY_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}
UNARY_OPERATORS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}
FUNCTIONS = {
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "abs": np.abs,
}
ALLOWED_HELP = (
    "Utilisez les noms de variables, des nombres, les opérateurs + - * / **, "
    "des parenthèses et les fonctions log, log10, sqrt, exp, abs."
)


class FormulaError(ValueError):
    """Formule invalide, avec un message destiné à l'utilisateur."""


def _constant_value(node: ast.AST) -> np.float64 | None:
    """Valeur numérique d'un nœud constant, éventuellement précédé d'un signe."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return np.float64(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _constant_value(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _evaluate(node: ast.AST, df: pd.DataFrame):
    constant = _constant_value(node)
    if constant is not None:
        return constant
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, df)
    if isinstance(node, ast.Name):
        if node.id not in df.columns:
            available = ", ".join(map(str, df.columns))
            raise FormulaError(f"La variable « {node.id} » n'existe pas. Variables disponibles : {available}.")
        return pd.to_numeric(df[node.id], errors="coerce")
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, df))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        if isinstance(node.op, ast.Pow):
            exponent = _constant_value(node.right)
            if exponent is None or abs(exponent) > MAX_EXPONENT:
                raise FormulaError(f"L'exposant doit être une constante comprise entre -{MAX_EXPONENT} et {MAX_EXPONENT}.")
        return BINARY_OPERATORS[type(node.op)](_evaluate(node.left, df), _evaluate(node.right, df))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise FormulaError(f"Fonction non autorisée. {ALLOWED_HELP}")
        if len(node.args) != 1 or node.keywords:
            raise FormulaError("Chaque fonction accepte exactement un argument.")
        return FUNCTIONS[node.func.id](_evaluate(node.args[0], df))
    raise FormulaError(f"Élément non autorisé dans la formule. {ALLOWED_HELP}")


def parse_formula(formula: str) -> ast.Expression:
    """Vérifie la longueur et la syntaxe de la formule."""
    text = (formula or "").strip()
    if not text:
        raise FormulaError("La formule est vide.")
    if len(text) > MAX_FORMULA_LENGTH:
        raise FormulaError(f"La formule ne doit pas dépasser {MAX_FORMULA_LENGTH} caractères.")
    try:
        return ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise FormulaError("Formule mal écrite : vérifiez les parenthèses et les opérateurs.") from exc


def evaluate_formula(formula: str, df: pd.DataFrame) -> pd.Series:
    """Calcule la formule sur chaque observation. Les résultats infinis deviennent manquants."""
    tree = parse_formula(formula)
    with np.errstate(all="ignore"):
        result = _evaluate(tree, df)
    values = pd.Series(result, index=df.index, dtype="float64")
    return values.mask(np.isinf(values))