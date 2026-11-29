"""Deep Learning avec TensorFlow/Keras : préparation, architecture, entraînement, évaluation et sauvegarde.

TensorFlow est importé à la demande : les fonctions de préparation et de métriques restent
utilisables même si TensorFlow n'est pas installé.

Règles appliquées :
- les transformations (imputation, encodage, mise à l'échelle, cible) sont apprises sur l'entraînement ;
- la validation sert à l'arrêt anticipé, le test n'est utilisé qu'à l'évaluation finale ;
- le prétraitement est sauvegardé avec le modèle pour garantir des prédictions reproductibles.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from modules.logistic_model import threshold_metrics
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
from modules.modeling_common import MIN_TEST, MIN_TRAIN, Encoder, ModelingError, fit_encoder, transform_encoder

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROBLEM_REG = "regression"
PROBLEM_BIN = "binaire"
PROBLEM_MULTI = "multiclasse"
ACTIVATIONS = ("relu", "tanh", "elu", "selu", "swish", "gelu", "sigmoid")
OPTIMIZERS = ("adam", "rmsprop", "sgd")
REGRESSION_LOSSES = ("mse", "mae", "huber")
MAX_HIDDEN_LAYERS = 6
MAX_UNITS = 512
MAX_DROPOUT = 0.5
MODELS_DIR = Path(__file__).resolve().parent.parent / "modeles_deep"
BUNDLE_MODEL = "modele.keras"
BUNDLE_PREP = "preprocesseur.json"
BUNDLE_META = "meta.json"


def _keras():
    from tensorflow import keras
    return keras


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        return False
    return True


# ----- Prétraitement appris sur l'entraînement -----

@dataclass
class Preprocessor:
    numeric: list
    categorical: list
    medians: dict
    modes: dict
    categories: dict
    columns: list
    scale_method: str
    scale_params: dict
    problem: str
    classes: list | None
    y_center: float = 0.0
    y_scale: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Preprocessor":
        return cls(**data)

    def encoder(self) -> Encoder:
        return Encoder(self.numeric, self.categorical, self.medians, self.modes, self.categories, self.columns)


def fit_preprocessor(X_train: pd.DataFrame, numeric, categorical, scale_method: str,
                     problem: str, classes, y_train: pd.Series | None) -> Preprocessor:
    if scale_method not in ("standard", "minmax"):
        raise ModelingError(f"Mise à l'échelle inconnue : {scale_method}.")
    enc = fit_encoder(X_train, numeric, categorical)
    encoded = transform_encoder(enc, X_train)

    scale_params = {}
    for col in numeric:
        values = encoded[col]
        if scale_method == "standard":
            center, scale = float(values.mean()), float(values.std(ddof=0))
        else:
            center, scale = float(values.min()), float(values.max() - values.min())
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        scale_params[col] = [center, scale]

    y_center, y_scale = 0.0, 1.0
    if problem == PROBLEM_REG:
        y_center = float(y_train.mean())
        y_scale = float(y_train.std(ddof=0))
        if not np.isfinite(y_scale) or y_scale <= 0:
            y_scale = 1.0

    return Preprocessor(
        numeric=list(numeric), categorical=list(categorical),
        medians=enc.medians, modes=enc.modes, categories=enc.categories, columns=enc.columns,
        scale_method=scale_method, scale_params=scale_params, problem=problem, classes=classes,
        y_center=y_center, y_scale=y_scale,
    )


def transform_preprocessor(prep: Preprocessor, X: pd.DataFrame) -> np.ndarray:
    """Applique exactement le prétraitement appris. Les catégories inconnues donnent des zéros."""
    encoded = transform_encoder(prep.encoder(), X)
    for col in prep.numeric:
        center, scale = prep.scale_params[col]
        encoded[col] = (encoded[col] - center) / scale
    return encoded[prep.columns].to_numpy(dtype=np.float32)


def transform_target(prep: Preprocessor, y: np.ndarray) -> np.ndarray:
    return ((np.asarray(y, dtype=float) - prep.y_center) / prep.y_scale).astype(np.float32)


def split_three(y: pd.Series, test_size: float, val_size: float, seed: int, stratify: bool):
    """Découpage en entraînement, validation et test. Retourne des positions (indices entiers)."""
    if not 0.1 <= test_size <= 0.3 or not 0.1 <= val_size <= 0.3:
        raise ModelingError("Les proportions de test et de validation doivent être comprises entre 10 % et 30 %.")
    positions = np.arange(len(y))
    labels = y.to_numpy() if stratify else None
    try:
        idx_rest, idx_te = train_test_split(positions, test_size=test_size, random_state=seed, stratify=labels)
        rest_labels = labels[idx_rest] if stratify else None
        idx_tr, idx_va = train_test_split(
            idx_rest, test_size=val_size / (1 - test_size), random_state=seed, stratify=rest_labels,
        )
    except ValueError as exc:
        raise ModelingError("Découpage impossible : réduisez les proportions ou vérifiez les effectifs des classes.") from exc
    if len(idx_tr) < MIN_TRAIN or len(idx_va) < MIN_TEST or len(idx_te) < MIN_TEST:
        raise ModelingError("Le découpage laisse trop peu d'observations dans l'un des ensembles.")
    return idx_tr, idx_va, idx_te


# ----- Architecture -----

def output_config(problem: str, n_classes: int, regression_loss: str) -> dict:
    if problem == PROBLEM_REG:
        return {"out_units": 1, "out_act": "linear", "loss": regression_loss,
                "metrics": ["mae", "root_mean_squared_error"]}
    if problem == PROBLEM_BIN:
        return {"out_units": 1, "out_act": "sigmoid", "loss": "binary_crossentropy",
                "metrics": ["accuracy", "auc", "precision", "recall"]}
    return {"out_units": n_classes, "out_act": "softmax",
            "loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]}


def make_optimizer(name: str, learning_rate: float):
    keras = _keras()
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=learning_rate)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate)
    raise ModelingError(f"Optimiseur inconnu : {name}.")


def build_model(input_dim: int, problem: str, n_classes: int, hidden: list[dict],
                optimizer_name: str, learning_rate: float, regression_loss: str,
                l1: float, l2: float):
    """Construit le réseau Keras à partir des paramètres choisis par l'utilisateur."""
    if not 1 <= len(hidden) <= MAX_HIDDEN_LAYERS:
        raise ModelingError(f"Le réseau doit comporter entre 1 et {MAX_HIDDEN_LAYERS} couches cachées.")
    for spec in hidden:
        if not 1 <= spec["units"] <= MAX_UNITS:
            raise ModelingError(f"Le nombre de neurones doit être compris entre 1 et {MAX_UNITS}.")
        if not 0 <= spec["dropout"] <= MAX_DROPOUT:
            raise ModelingError(f"Le dropout doit être compris entre 0 et {MAX_DROPOUT}.")
        if spec["activation"] not in ACTIVATIONS:
            raise ModelingError(f"Activation non prise en charge : {spec['activation']}.")

    keras = _keras()
    cfg = output_config(problem, n_classes, regression_loss)
    regularizer = keras.regularizers.L1L2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

    layers = [keras.layers.Input(shape=(input_dim,))]
    for spec in hidden:
        use_bn = bool(spec["batchnorm"])
        layers.append(keras.layers.Dense(
            spec["units"],
            activation=None if use_bn else spec["activation"],
            kernel_regularizer=regularizer,
        ))
        if use_bn:
            layers.append(keras.layers.BatchNormalization())
            layers.append(keras.layers.Activation(spec["activation"]))
        if spec["dropout"] > 0:
            layers.append(keras.layers.Dropout(spec["dropout"]))
    layers.append(keras.layers.Dense(cfg["out_units"], activation=cfg["out_act"]))

    model = keras.Sequential(layers, name="reseau_deep_learning")
    model.compile(
        optimizer=make_optimizer(optimizer_name, learning_rate),
        loss=cfg["loss"],
        metrics=cfg["metrics"],
    )
    return model


def architecture_summary(model) -> dict:
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    trainable = int(sum(int(np.prod(v.shape)) for v in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(v.shape)) for v in model.non_trainable_weights))
    return {
        "text": "\n".join(lines),
        "trainable": trainable,
        "non_trainable": non_trainable,
        "input_shape": tuple(model.input_shape),
        "output_shape": tuple(model.output_shape),
    }


# ----- Entraînement -----

def _progress_callback(keras, fn, total: int):
    class _Progress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            fn(epoch + 1, total, dict(logs or {}))

    return _Progress()


def train_network(model, X_tr, y_tr, X_va, y_va, *, epochs: int, batch_size: int, patience: int,
                  lr_patience: int, checkpoint_path: Path, class_weight, seed: int, progress=None) -> dict:
    keras = _keras()
    keras.utils.set_random_seed(seed)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=lr_patience, min_lr=1e-6),
    ]
    if progress is not None:
        callbacks.append(_progress_callback(keras, progress, epochs))

    start = time.perf_counter()
    fit = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        shuffle=True,
        verbose=0,
    )
    duration = time.perf_counter() - start
    history = {k: [float(v) for v in values] for k, values in fit.history.items()}
    return {
        "history": history,
        "duration": duration,
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
    }


def diagnose_fit(history: dict, epochs_run: int, epochs_max: int) -> list[str]:
    """Explications en français. Ce sont des indices, pas des preuves : ils dépendent du problème."""
    train_loss = history["loss"][-1]
    val_loss = history["val_loss"][-1]
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    messages = []
    if val_loss > 0 and (val_loss - train_loss) / max(val_loss, 1e-9) > 0.2 and train_loss < val_loss:
        messages.append(
            "Écart notable entre l'entraînement et la validation : signe possible de surapprentissage. "
            "Essayez davantage de dropout, une régularisation L1/L2, moins de neurones ou davantage de données."
        )
    else:
        messages.append("Les courbes d'entraînement et de validation restent proches : pas de signe marqué de surapprentissage.")
    if epochs_run < epochs_max:
        messages.append(
            f"Arrêt anticipé à l'époque {epochs_run} : la meilleure performance de validation est à l'époque {best_epoch}."
        )
    else:
        messages.append(
            "Le nombre maximal d'époques est atteint : la validation s'améliore peut-être encore. "
            "Essayez davantage d'époques."
        )
    messages.append(
        "Un réseau plus profond ou plus large n'est pas forcément meilleur : sur des données tabulaires de taille "
        "petite ou moyenne, un modèle classique (Gradient Boosting, Random Forest) fait souvent aussi bien."
    )
    return messages


# ----- Évaluation -----

def evaluate_network(model, X, y_true, prep: Preprocessor, threshold: float = 0.5) -> dict:
    raw = np.asarray(model.predict(X, verbose=0), dtype=float)
    y_true = np.asarray(y_true)

    if prep.problem == PROBLEM_REG:
        pred = raw.ravel() * prep.y_scale + prep.y_center
        return {"pred": pred, "proba": None, "p1": None, "metrics": regression_scores(y_true, pred)}

    if prep.problem == PROBLEM_BIN:
        p1 = raw.ravel()
        proba = np.column_stack([1 - p1, p1])
        pred = (p1 >= threshold).astype(int)
        metrics = classification_scores(y_true, pred, proba, 2)
        metrics["Spécificité"] = threshold_metrics(y_true, p1, threshold)["Spécificité"]
        return {"pred": pred, "proba": proba, "p1": p1, "metrics": metrics}

    pred = raw.argmax(axis=1)
    metrics = classification_scores(y_true, pred, raw, len(prep.classes))
    return {"pred": pred, "proba": raw, "p1": None, "metrics": metrics}


def baseline_scores(y_train, y_test, problem: str) -> dict:
    """Prédicteur naïf : moyenne (régression) ou classe majoritaire (classification)."""
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if problem == PROBLEM_REG:
        pred = np.full(len(y_test), float(y_train.mean()))
        return {"RMSE (référence moyenne)": float(np.sqrt(np.mean((y_test - pred) ** 2)))}
    majority = pd_mode(y_train)
    return {"Accuracy (référence classe majoritaire)": float(np.mean(y_test == majority))}


def pd_mode(values: np.ndarray):
    unique, counts = np.unique(values, return_counts=True)
    return unique[np.argmax(counts)]


# ----- Comparaison avec les modèles de Machine Learning -----

def _comparison_row(label, problem_label, metrics, is_reg, train_s, pred_ms, params_text) -> dict:
    main_key = "RMSE" if is_reg else ("ROC-AUC" if problem_label == "binaire" else "Accuracy")
    secondary = ", ".join(
        f"{k} = {v:.3f}" for k, v in metrics.items()
        if k != main_key and v is not None and not (isinstance(v, float) and np.isnan(v))
    )
    return {
        "Modèle": label,
        "Type de problème": problem_label,
        "Métrique principale": main_key,
        "Valeur principale": metrics.get(main_key),
        "Métriques secondaires": secondary,
        "Durée d'entraînement (s)": round(train_s, 3),
        "Temps de prédiction (ms)": round(pred_ms, 2),
        "Paramètres principaux": params_text,
    }


def compare_with_ml(X: pd.DataFrame, y: pd.Series, idx_tr, idx_te, numeric, categorical,
                    problem: str, n_classes: int, dl_row: dict, seed: int) -> pd.DataFrame:
    """Compare le réseau aux modèles ML compatibles, sur exactement le même découpage de test."""
    is_reg = problem == PROBLEM_REG
    ml_problem = REGRESSION if is_reg else CLASSIFICATION
    problem_label = "régression" if is_reg else ("binaire" if n_classes == 2 else "multiclasse")
    names = ["elasticnet", "random_forest", "gradient_boosting"] if is_reg else [
        "logistic", "random_forest", "gradient_boosting",
    ]
    labels = {
        "elasticnet": "ElasticNet", "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting", "logistic": "Régression logistique",
    }

    X_tr, X_te = X.iloc[idx_tr], X.iloc[idx_te]
    y_tr, y_te = y.iloc[idx_tr], y.iloc[idx_te]
    rows = [dl_row]
    for name in names:
        pipe = build_pipeline(name, ml_problem, numeric, categorical, DEFAULT_PARAMS[name], seed)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(X_te)
        proba = None if is_reg else pipe.predict_proba(X_te)
        pred_ms = (time.perf_counter() - t1) * 1000
        metrics = regression_scores(y_te, pred) if is_reg else classification_scores(
            y_te, pred, proba, n_classes,
        )
        rows.append(_comparison_row(
            labels[name], problem_label, metrics, is_reg, train_s, pred_ms,
            ", ".join(f"{k}={v}" for k, v in DEFAULT_PARAMS[name].items()),
        ))
    return pd.DataFrame(rows)


# ----- Expérience complète -----

def validate_problem(problem: str, n_classes: int) -> None:
    if problem == PROBLEM_BIN and n_classes != 2:
        raise ModelingError(f"La classification binaire exige exactement 2 classes (il y en a {n_classes}).")
    if problem == PROBLEM_MULTI and n_classes <= 2:
        raise ModelingError(f"La classification multiclasse exige au moins 3 classes (il y en a {n_classes}).")


def run_experiment(df: pd.DataFrame, target: str, numeric, categorical, problem: str, *,
                   test_size: float, val_size: float, seed: int, epochs: int, batch_size: int,
                   patience: int, lr_patience: int, scale_method: str, hidden: list[dict],
                   optimizer_name: str, learning_rate: float, regression_loss: str,
                   l1: float, l2: float, balance: bool, progress=None) -> dict:
    ml_problem = REGRESSION if problem == PROBLEM_REG else CLASSIFICATION
    features_num = [c for c in numeric if c != target]
    features_cat = [c for c in categorical if c != target]
    X, y, classes, _, removed = prepare_ml_data(df, target, features_num, features_cat, ml_problem)
    n_classes = len(classes) if classes else 0
    validate_problem(problem, n_classes)

    idx_tr, idx_va, idx_te = split_three(y, test_size, val_size, seed, stratify=problem != PROBLEM_REG)

    X_tr_raw = X.iloc[idx_tr]
    num_a, cat_a, dropped = active_features(X_tr_raw, features_num, features_cat)
    cols = num_a + cat_a
    X_active = X[cols]

    y_arr = y.to_numpy()
    y_tr_raw = y_arr[idx_tr]
    prep = fit_preprocessor(
        X_active.iloc[idx_tr], num_a, cat_a, scale_method, problem, classes,
        pd.Series(y_tr_raw) if problem == PROBLEM_REG else None,
    )
    Xa = transform_preprocessor(prep, X_active)
    Xa_tr, Xa_va, Xa_te = Xa[idx_tr], Xa[idx_va], Xa[idx_te]

    if problem == PROBLEM_REG:
        y_tr_t = transform_target(prep, y_tr_raw)
        y_va_t = transform_target(prep, y_arr[idx_va])
        class_weight = None
    else:
        y_tr_t = y_tr_raw.astype(np.int32)
        y_va_t = y_arr[idx_va].astype(np.int32)
        class_weight = None
        if balance:
            weights = compute_class_weight("balanced", classes=np.unique(y_tr_t), y=y_tr_t)
            class_weight = {int(c): float(w) for c, w in zip(np.unique(y_tr_t), weights)}

    model = build_model(
        Xa.shape[1], problem, n_classes, hidden, optimizer_name, learning_rate,
        regression_loss, l1, l2,
    )
    summary = architecture_summary(model)

    checkpoint = MODELS_DIR / "_temp" / f"meilleur_{seed}.keras"
    train_info = train_network(
        model, Xa_tr, y_tr_t, Xa_va, y_va_t, epochs=epochs, batch_size=batch_size,
        patience=patience, lr_patience=lr_patience, checkpoint_path=checkpoint,
        class_weight=class_weight, seed=seed, progress=progress,
    )

    evaluation = evaluate_network(model, Xa_te, y_arr[idx_te], prep)
    t0 = time.perf_counter()
    model.predict(Xa_te, verbose=0)
    predict_ms = (time.perf_counter() - t0) * 1000
    baseline = baseline_scores(y_tr_raw, y_arr[idx_te], problem)

    dl_row = _comparison_row(
        "Réseau de neurones (Keras)",
        "régression" if problem == PROBLEM_REG else ("binaire" if problem == PROBLEM_BIN else "multiclasse"),
        evaluation["metrics"], problem == PROBLEM_REG, train_info["duration"], predict_ms,
        f"couches={[h['units'] for h in hidden]}, optimiseur={optimizer_name}, lr={learning_rate}",
    )
    comparison = compare_with_ml(X_active, y, idx_tr, idx_te, num_a, cat_a, problem, n_classes, dl_row, seed)

    meta = {
        "cible": target,
        "problème": problem,
        "variables": cols,
        "classes": classes,
        "métriques_test": evaluation["metrics"],
        "époques_exécutées": train_info["epochs_run"],
        "meilleure_époque": train_info["best_epoch"],
        "durée_entraînement_s": train_info["duration"],
        "architecture": hidden,
        "optimiseur": optimizer_name,
        "taux_apprentissage": learning_rate,
        "perte": regression_loss if problem == PROBLEM_REG else "auto",
        "graine": seed,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    return {
        "model": model,
        "prep": prep,
        "history": train_info["history"],
        "train_info": train_info,
        "summary": summary,
        "evaluation": evaluation,
        "baseline": baseline,
        "comparison": comparison,
        "y_test": y_arr[idx_te],
        "classes": classes,
        "problem": problem,
        "n_classes": n_classes,
        "n_train": len(idx_tr),
        "n_val": len(idx_va),
        "n_test": len(idx_te),
        "removed": removed,
        "dropped": dropped,
        "epochs_max": epochs,
        "predict_ms": predict_ms,
        "meta": meta,
    }


# ----- Sauvegarde et réutilisation -----

def save_bundle(model, prep: Preprocessor, meta: dict) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = MODELS_DIR / f"reseau_{prep.problem}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / BUNDLE_MODEL)
    (folder / BUNDLE_PREP).write_text(json.dumps(prep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / BUNDLE_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return folder


def list_bundles() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    return sorted(
        (p for p in MODELS_DIR.iterdir() if p.is_dir() and (p / BUNDLE_MODEL).exists()),
        reverse=True,
    )


def load_bundle(folder: Path):
    """Charge un modèle créé par cette application. Ne chargez que des dossiers que vous avez générés."""
    keras = _keras()
    folder = Path(folder)
    for name in (BUNDLE_MODEL, BUNDLE_PREP, BUNDLE_META):
        if not (folder / name).exists():
            raise ModelingError(f"Fichier manquant dans le modèle sauvegardé : {name}.")
    model = keras.models.load_model(folder / BUNDLE_MODEL)
    prep = Preprocessor.from_dict(json.loads((folder / BUNDLE_PREP).read_text(encoding="utf-8")))
    meta = json.loads((folder / BUNDLE_META).read_text(encoding="utf-8"))
    return model, prep, meta


def validate_new_data(prep: Preprocessor, df_new: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Vérifie la présence, les types et les catégories des nouvelles données avant toute prédiction."""
    required = prep.numeric + prep.categorical
    missing = [c for c in required if c not in df_new.columns]
    if missing:
        raise ModelingError(f"Colonnes manquantes dans les nouvelles données : {', '.join(missing)}.")

    X = df_new[required].copy()
    for col in prep.numeric:
        converted = pd.to_numeric(X[col], errors="coerce")
        invalid = converted.isna() & X[col].notna()
        if invalid.any():
            raise ModelingError(f"« {col} » contient {int(invalid.sum())} valeur(s) non numérique(s).")
        X[col] = converted

    unseen = {}
    for col in prep.categorical:
        known = set(prep.categories[col])
        values = X[col].dropna().astype(str)
        count = int((~values.isin(known)).sum())
        if count:
            unseen[col] = count
    return X, unseen


def predict_new(model, prep: Preprocessor, X_new: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    Xa = transform_preprocessor(prep, X_new)
    raw = np.asarray(model.predict(Xa, verbose=0), dtype=float)
    if prep.problem == PROBLEM_REG:
        return pd.DataFrame({"Prédiction": raw.ravel() * prep.y_scale + prep.y_center}, index=X_new.index)
    if prep.problem == PROBLEM_BIN:
        p1 = raw.ravel()
        return pd.DataFrame({
            "Probabilité classe positive": np.round(p1, 4),
            "Classe prédite": np.where(p1 >= threshold, prep.classes[1], prep.classes[0]),
        }, index=X_new.index)
    labels = np.array(prep.classes)[raw.argmax(axis=1)]
    table = pd.DataFrame(np.round(raw, 4), index=X_new.index, columns=[f"P({c})" for c in prep.classes])
    table.insert(0, "Classe prédite", labels)
    return table