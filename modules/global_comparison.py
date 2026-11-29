"""Comparaison globale : statistiques, Machine Learning et Deep Learning sur un protocole unique.

Protocole :
- un découpage entraînement / validation / test, identique pour tous les modèles ;
- le meilleur modèle est choisi sur la validation, le test sert à la vérification finale ;
- les métriques sont calculées par une seule fonction, quelle que soit la famille du modèle ;
- le seuil de classification binaire est fixé à 0,5 pour tous les modèles.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.utils.class_weight import compute_class_weight

from modules import deep_learning as dl
from modules.ml_common import (
    CLASSIFICATION,
    DEFAULT_PARAMS,
    REGRESSION,
    active_features,
    build_pipeline,
    classification_scores,
    prepare_ml_data,
    regression_scores,
)
from modules.modeling_common import ModelingError, fit_encoder, transform_encoder

MODELS_DIR = Path(__file__).resolve().parent.parent / "modeles_globaux"
TEMP_DIR = MODELS_DIR / "_temp"
SPLITS = ("train", "val", "test")
SPLIT_LABELS = {"train": "Entraînement", "val": "Validation", "test": "Test"}
THRESHOLD = 0.5
MIN_TRAIN_WARNING = 50
MIN_TEST_WARNING = 20
IMBALANCE_WARNING = 0.10
LARGE_DATA_WARNING = 50_000
OVERFIT_TOLERANCE = 0.10

PROTOCOL_NOTES = [
    "Protocole : un découpage unique entraînement / validation / test, identique pour tous les modèles.",
    "Sélection : le meilleur modèle est choisi sur la validation. Le jeu de test sert uniquement à la vérification finale.",
    "Hyperparamètres : les modèles de Machine Learning utilisent des valeurs par défaut, sans réglage. "
    "La comparaison évalue ces configurations, pas leur optimum.",
    "Limites : les statistiques, le Machine Learning et le Deep Learning n'ont pas le même coût de calcul. "
    "Un modèle plus lent n'est pas forcément meilleur, et un réseau de neurones ne surpasse pas systématiquement "
    "les méthodes classiques sur des données tabulaires de petite ou moyenne taille.",
]

FAMILY_OF = {
    "ols": "Statistique",
    "logit": "Statistique",
    "elasticnet": "Machine Learning",
    "random_forest": "Machine Learning",
    "gradient_boosting": "Machine Learning",
    "logistic": "Machine Learning",
    "dl": "Deep Learning",
}
LABEL_OF = {
    "ols": "Régression linéaire (statsmodels)",
    "logit": "Régression logistique (statsmodels)",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "logistic": "Régression logistique (scikit-learn)",
    "dl": "Réseau de neurones (Keras)",
}
MODELS_BY_PROBLEM = {
    dl.PROBLEM_REG: ("ols", "elasticnet", "random_forest", "gradient_boosting", "dl"),
    dl.PROBLEM_BIN: ("logit", "logistic", "random_forest", "gradient_boosting", "dl"),
    dl.PROBLEM_MULTI: ("logistic", "random_forest", "gradient_boosting", "dl"),
}
# Valeur True : plus grand est meilleur. False : plus petit est meilleur.
METRICS = {
    dl.PROBLEM_REG: {"RMSE": False, "MAE": False, "R²": True},
    dl.PROBLEM_BIN: {"ROC-AUC": True, "F1-score": True, "Accuracy": True, "Précision": True, "Rappel": True},
    dl.PROBLEM_MULTI: {"Accuracy": True, "F1-score": True, "Précision": True, "Rappel": True, "ROC-AUC": True},
}


def config_signature(cfg: dict) -> str:
    """Empreinte de la configuration : permet de détecter un changement depuis le dernier calcul."""
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


# ----- Protocole commun -----

def data_warnings(cfg: dict, proto: dict) -> list[str]:
    messages = []
    n_train = len(proto["splits"]["train"][1])
    n_test = len(proto["splits"]["test"][1])
    if n_train < MIN_TRAIN_WARNING:
        messages.append(f"Jeu d'entraînement très petit ({n_train} observations) : les résultats sont instables.")
    if n_test < MIN_TEST_WARNING:
        messages.append(f"Jeu de test très petit ({n_test} observations) : les métriques de test sont peu fiables.")
    if proto["removed"]:
        messages.append(f"{proto['removed']} observation(s) exclue(s) car la cible est manquante.")
    if proto["dropped"]:
        messages.append(f"Variables constantes écartées : {', '.join(proto['dropped'])}.")
    if proto["n_total"] > LARGE_DATA_WARNING:
        messages.append(
            "Grand jeu de données : Random Forest, Gradient Boosting et le Deep Learning peuvent être lents. "
            "Réduisez les modèles ou le nombre d'époques."
        )
    if proto["classes"]:
        y_tr = proto["splits"]["train"][1].astype(int)
        counts = np.bincount(y_tr, minlength=proto["n_classes"])
        share = counts / counts.sum()
        if share.min() < IMBALANCE_WARNING:
            messages.append(
                f"Classes déséquilibrées (plus petite classe : {share.min():.1%}). L'exactitude peut être trompeuse : "
                "privilégiez F1, rappel et ROC-AUC. Pondération des classes pour le Deep Learning : "
                f"{'activée' if cfg['dl_balance'] else 'désactivée'}."
            )
    return messages


def build_protocol(df: pd.DataFrame, cfg: dict) -> dict:
    problem = cfg["problem"]
    ml_problem = REGRESSION if problem == dl.PROBLEM_REG else CLASSIFICATION
    numeric = [c for c in cfg["numeric"] if c != cfg["target"]]
    categorical = [c for c in cfg["categorical"] if c != cfg["target"]]

    X, y, classes, _, removed = prepare_ml_data(df, cfg["target"], numeric, categorical, ml_problem)
    n_classes = len(classes) if classes else 0
    if problem != dl.PROBLEM_REG:
        dl.validate_problem(problem, n_classes)

    idx_tr, idx_va, idx_te = dl.split_three(
        y, cfg["test_size"], cfg["val_size"], cfg["seed"], stratify=problem != dl.PROBLEM_REG,
    )
    num_a, cat_a, dropped = active_features(X.iloc[idx_tr], numeric, categorical)
    cols = num_a + cat_a
    X = X[cols]
    y_arr = y.to_numpy()

    proto = {
        "num": num_a,
        "cat": cat_a,
        "dropped": dropped,
        "removed": removed,
        "classes": classes,
        "n_classes": n_classes,
        "n_total": len(y_arr),
        "splits": {
            "train": (X.iloc[idx_tr], y_arr[idx_tr]),
            "val": (X.iloc[idx_va], y_arr[idx_va]),
            "test": (X.iloc[idx_te], y_arr[idx_te]),
        },
    }
    proto["warnings"] = data_warnings(cfg, proto)
    return proto


def compute_scores(problem: str, y, pred, proba, n_classes: int) -> dict:
    """Une seule procédure de métriques pour toutes les familles de modèles."""
    if problem == dl.PROBLEM_REG:
        return regression_scores(y, pred)
    return classification_scores(y, pred, proba, n_classes)


def _keras_outputs(raw, prep: dl.Preprocessor):
    raw = np.asarray(raw, dtype=float)
    if prep.problem == dl.PROBLEM_REG:
        return raw.ravel() * prep.y_scale + prep.y_center, None
    if prep.problem == dl.PROBLEM_BIN:
        p1 = raw.ravel()
        return (p1 >= THRESHOLD).astype(int), np.column_stack([1 - p1, p1])
    return raw.argmax(axis=1), raw


# ----- Entraînement par famille -----

def run_sklearn_model(name: str, cfg: dict, proto: dict) -> dict:
    ml_problem = REGRESSION if cfg["problem"] == dl.PROBLEM_REG else CLASSIFICATION
    X_tr, y_tr = proto["splits"]["train"]
    params = dict(DEFAULT_PARAMS[name])
    pipe = build_pipeline(name, ml_problem, proto["num"], proto["cat"], params, cfg["seed"])

    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    duration = time.perf_counter() - t0

    is_clf = ml_problem == CLASSIFICATION
    pred, proba = {}, {}
    for s in SPLITS:
        Xs = proto["splits"][s][0]
        pred[s] = pipe.predict(Xs)
        proba[s] = pipe.predict_proba(Xs) if is_clf else None

    t1 = time.perf_counter()
    pipe.predict(proto["splits"]["test"][0])
    predict_ms = (time.perf_counter() - t1) * 1000

    return {
        "pred": pred, "proba": proba, "duration": duration, "predict_ms": predict_ms,
        "params": params, "artifact": {"kind": "sklearn", "obj": pipe}, "history": None,
    }


def _linear_design(proto: dict):
    X_tr, _ = proto["splits"]["train"]
    enc = fit_encoder(X_tr, proto["num"], proto["cat"])

    def design(X):
        return sm.add_constant(transform_encoder(enc, X), has_constant="add")

    return enc, design


def run_ols(proto: dict) -> dict:
    X_tr, y_tr = proto["splits"]["train"]
    enc, design = _linear_design(proto)
    D_tr = design(X_tr)
    if D_tr.shape[1] >= len(y_tr) - 1:
        raise ModelingError("Trop de variables explicatives pour le nombre d'observations d'entraînement.")

    t0 = time.perf_counter()
    model = sm.OLS(np.asarray(y_tr, dtype=float), D_tr).fit()
    duration = time.perf_counter() - t0
    if not np.all(np.isfinite(np.asarray(model.params))):
        raise ModelingError("Coefficients non finis : vérifiez la colinéarité des variables.")

    pred = {s: np.asarray(model.predict(design(proto["splits"][s][0])), dtype=float) for s in SPLITS}
    t1 = time.perf_counter()
    model.predict(design(proto["splits"]["test"][0]))
    predict_ms = (time.perf_counter() - t1) * 1000

    payload = {
        "famille": "régression linéaire",
        "encoder": asdict(enc),
        "names": list(D_tr.columns),
        "params": [float(p) for p in np.asarray(model.params)],
    }
    return {
        "pred": pred, "proba": {s: None for s in SPLITS}, "duration": duration, "predict_ms": predict_ms,
        "params": {"méthode": "moindres carrés ordinaires", "variables après encodage": int(D_tr.shape[1] - 1)},
        "artifact": {"kind": "linear", "payload": payload}, "history": None,
    }


def run_logit(proto: dict) -> dict:
    X_tr, y_tr = proto["splits"]["train"]
    enc, design = _linear_design(proto)
    D_tr = design(X_tr)
    if D_tr.shape[1] >= len(y_tr) - 1:
        raise ModelingError("Trop de variables explicatives pour le nombre d'observations d'entraînement.")

    t0 = time.perf_counter()
    try:
        model = sm.Logit(np.asarray(y_tr, dtype=float), D_tr).fit(disp=0, maxiter=200)
    except Exception as exc:
        raise ModelingError(
            "Le modèle logistique statistique ne converge pas (séparation parfaite ou colinéarité). "
            "Retirez une variable explicative."
        ) from exc
    duration = time.perf_counter() - t0
    if not model.mle_retvals.get("converged", True):
        raise ModelingError("Convergence non atteinte : retirez une variable explicative ou réduisez les modalités.")

    p1 = {s: np.asarray(model.predict(design(proto["splits"][s][0])), dtype=float) for s in SPLITS}
    t1 = time.perf_counter()
    model.predict(design(proto["splits"]["test"][0]))
    predict_ms = (time.perf_counter() - t1) * 1000

    payload = {
        "famille": "régression logistique",
        "encoder": asdict(enc),
        "names": list(D_tr.columns),
        "params": [float(p) for p in np.asarray(model.params)],
    }
    return {
        "pred": {s: (p1[s] >= THRESHOLD).astype(int) for s in SPLITS},
        "proba": {s: np.column_stack([1 - p1[s], p1[s]]) for s in SPLITS},
        "duration": duration, "predict_ms": predict_ms,
        "params": {"méthode": "maximum de vraisemblance", "seuil": THRESHOLD},
        "artifact": {"kind": "linear", "payload": payload}, "history": None,
    }


def run_dl(cfg: dict, proto: dict, progress=None) -> dict:
    problem = cfg["problem"]
    X_tr, y_tr = proto["splits"]["train"]
    X_va, y_va = proto["splits"]["val"]

    prep = dl.fit_preprocessor(
        X_tr, proto["num"], proto["cat"], cfg["dl_scale"], problem, proto["classes"],
        pd.Series(y_tr) if problem == dl.PROBLEM_REG else None,
    )
    Xa = {s: dl.transform_preprocessor(prep, proto["splits"][s][0]) for s in SPLITS}

    class_weight = None
    if problem == dl.PROBLEM_REG:
        t_tr = dl.transform_target(prep, y_tr)
        t_va = dl.transform_target(prep, y_va)
    else:
        t_tr = y_tr.astype(np.int32)
        t_va = y_va.astype(np.int32)
        if cfg["dl_balance"]:
            present = np.unique(t_tr)
            weights = compute_class_weight("balanced", classes=present, y=t_tr)
            class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    model = dl.build_model(
        Xa["train"].shape[1], problem, proto["n_classes"], cfg["dl_hidden"],
        cfg["dl_optimizer"], cfg["dl_lr"], cfg["dl_loss"], cfg["dl_l1"], cfg["dl_l2"],
    )
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    info = dl.train_network(
        model, Xa["train"], t_tr, Xa["val"], t_va,
        epochs=cfg["dl_epochs"], batch_size=cfg["dl_batch"],
        patience=cfg["dl_patience"], lr_patience=cfg["dl_lr_patience"],
        checkpoint_path=TEMP_DIR / f"dl_{cfg['seed']}.keras",
        class_weight=class_weight, seed=cfg["seed"], progress=progress,
    )

    pred, proba = {}, {}
    for s in SPLITS:
        pred[s], proba[s] = _keras_outputs(model.predict(Xa[s], verbose=0), prep)

    t1 = time.perf_counter()
    model.predict(Xa["test"], verbose=0)
    predict_ms = (time.perf_counter() - t1) * 1000

    params = {
        "couches cachées (neurones)": [h["units"] for h in cfg["dl_hidden"]],
        "activations": [h["activation"] for h in cfg["dl_hidden"]],
        "dropout": [h["dropout"] for h in cfg["dl_hidden"]],
        "optimiseur": cfg["dl_optimizer"],
        "taux d'apprentissage": cfg["dl_lr"],
        "batch_size": cfg["dl_batch"],
        "époques exécutées": info["epochs_run"],
        "meilleure époque": info["best_epoch"],
        "L1": cfg["dl_l1"],
        "L2": cfg["dl_l2"],
        "graine": cfg["seed"],
    }
    return {
        "pred": pred, "proba": proba, "duration": info["duration"], "predict_ms": predict_ms,
        "params": params, "artifact": {"kind": "keras", "obj": model, "prep": prep},
        "history": info["history"],
    }


def run_model(name: str, cfg: dict, proto: dict, progress=None) -> dict:
    if name == "ols":
        return run_ols(proto)
    if name == "logit":
        return run_logit(proto)
    if name == "dl":
        return run_dl(cfg, proto, progress)
    return run_sklearn_model(name, cfg, proto)


# ----- Résultats -----

def score_result(name: str, raw: dict, proto: dict, cfg: dict) -> dict:
    problem = cfg["problem"]
    metric = cfg["metric"]
    metrics = {
        s: compute_scores(problem, proto["splits"][s][1], raw["pred"][s], raw["proba"][s], proto["n_classes"])
        for s in SPLITS
    }
    return {
        "name": name,
        "label": LABEL_OF[name],
        "family": FAMILY_OF[name],
        "status": "ok",
        "message": "",
        "metrics": metrics,
        "main_values": {s: metrics[s].get(metric) for s in SPLITS},
        "secondary": {k: v for k, v in metrics["test"].items() if k != metric},
        "pred": raw["pred"],
        "proba": raw["proba"],
        "y": {s: proto["splits"][s][1] for s in SPLITS},
        "duration": raw["duration"],
        "predict_ms": raw["predict_ms"],
        "params": raw["params"],
        "artifact": raw["artifact"],
        "history": raw.get("history"),
    }


def error_row(name: str, message: str) -> dict:
    return {
        "name": name, "label": LABEL_OF[name], "family": FAMILY_OF[name],
        "status": "erreur", "message": message, "metrics": None,
        "main_values": {s: None for s in SPLITS}, "secondary": {},
        "pred": None, "proba": None, "y": None, "duration": None,
        "predict_ms": None, "params": {}, "artifact": None, "history": None,
    }


def run_comparison(df: pd.DataFrame, cfg: dict, progress=None) -> dict:
    """Entraîne tous les modèles demandés sur le même protocole. Une erreur n'arrête pas les autres."""
    proto = build_protocol(df, cfg)
    results = []
    for name in cfg["models"]:
        try:
            raw = run_model(name, cfg, proto, progress if name == "dl" else None)
            results.append(score_result(name, raw, proto, cfg))
        except ModelingError as exc:
            results.append(error_row(name, str(exc)))
        except MemoryError:
            results.append(error_row(name, "Mémoire insuffisante : réduisez les données, les variables ou la taille du réseau."))
        except Exception as exc:
            results.append(error_row(name, f"Erreur d'entraînement : {exc}"))

    return {
        "protocol": proto,
        "results": results,
        "table": comparison_table(results, cfg["problem"], cfg["metric"]),
        "best": select_best(results, cfg["problem"], cfg["metric"]),
        "metric": cfg["metric"],
        "problem": cfg["problem"],
        "notes": PROTOCOL_NOTES,
        "signature": config_signature(cfg),
        "cfg": cfg,
    }


def comparison_table(results: list[dict], problem: str, metric: str) -> pd.DataFrame:
    greater = METRICS[problem][metric]
    rows = []
    for r in results:
        if r["status"] != "ok":
            rows.append({"Modèle": r["label"], "Famille": r["family"], "Statut": f"Erreur : {r['message']}"})
            continue
        tr, va, te = (r["main_values"][s] for s in SPLITS)
        gap = None
        if tr is not None and va is not None:
            gap = (tr - va) if greater else (va - tr)
        overfit = "non"
        if gap is not None and va is not None and gap > OVERFIT_TOLERANCE * max(abs(va), 1e-9):
            overfit = "oui"
        row = {
            "Modèle": r["label"],
            "Famille": r["family"],
            "Statut": "OK",
            f"{metric} – Entraînement": tr,
            f"{metric} – Validation": va,
            f"{metric} – Test": te,
            "Dégradation entraînement → validation": gap,
            "Surapprentissage possible": overfit,
        }
        for k, v in r["secondary"].items():
            row[f"{k} (test)"] = v
        row["Durée d'entraînement (s)"] = r["duration"]
        row["Temps de prédiction (ms)"] = r["predict_ms"]
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    ok = table[table["Statut"] == "OK"].sort_values(f"{metric} – Validation", ascending=not greater)
    errors = table[table["Statut"] != "OK"]
    return pd.concat([ok, errors], ignore_index=True)


def select_best(results: list[dict], problem: str, metric: str) -> dict | None:
    """Meilleur modèle selon la validation. Le test n'intervient jamais dans la sélection."""
    greater = METRICS[problem][metric]
    candidates = [
        r for r in results
        if r["status"] == "ok" and r["main_values"]["val"] is not None and np.isfinite(r["main_values"]["val"])
    ]
    if not candidates:
        return None
    key = lambda r: r["main_values"]["val"]
    return max(candidates, key=key) if greater else min(candidates, key=key)


# ----- Exports -----

def metrics_long(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if r["status"] != "ok":
            continue
        for split, metrics in r["metrics"].items():
            for name, value in metrics.items():
                rows.append({"Modèle": r["label"], "Découpage": SPLIT_LABELS[split], "Métrique": name, "Valeur": value})
    return pd.DataFrame(rows)


def params_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if r["status"] != "ok":
            continue
        for key, value in r["params"].items():
            rows.append({"Modèle": r["label"], "Paramètre": key, "Valeur": str(value)})
    return pd.DataFrame(rows)


def export_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8-sig")


def export_excel(table: pd.DataFrame, results: list[dict], warnings_list: list[str]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Comparaison", index=False)
        metrics_long(results).to_excel(writer, sheet_name="Découpages", index=False)
        params_table(results).to_excel(writer, sheet_name="Paramètres", index=False)
        pd.DataFrame({"Avertissement": warnings_list}).to_excel(writer, sheet_name="Avertissements", index=False)
    return buffer.getvalue()


# ----- Sauvegarde du modèle retenu -----

def save_model(result: dict | None, cfg: dict, proto: dict) -> Path:
    if result is None or result.get("artifact") is None:
        raise ModelingError("Aucun modèle valide à sauvegarder.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = MODELS_DIR / f"{result['name']}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    artifact = result["artifact"]

    if artifact["kind"] == "sklearn":
        joblib.dump(artifact["obj"], folder / "pipeline.joblib")
    elif artifact["kind"] == "keras":
        artifact["obj"].save(folder / "modele.keras")
        (folder / "preprocesseur.json").write_text(
            json.dumps(artifact["prep"].to_dict(), ensure_ascii=False, indent=2), encoding="utf-8",
        )
    elif artifact["kind"] == "linear":
        (folder / "coefficients.json").write_text(
            json.dumps(artifact["payload"], ensure_ascii=False, indent=2), encoding="utf-8",
        )
    else:
        raise ModelingError("Type de modèle non sauvegardable.")

    meta = {
        "modèle": result["label"],
        "famille": result["family"],
        "métrique_principale": cfg["metric"],
        "valeurs_principales": result["main_values"],
        "métriques_test": result["metrics"]["test"],
        "paramètres": result["params"],
        "variables": proto["num"] + proto["cat"],
        "classes": proto["classes"],
        "configuration": cfg,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return folder