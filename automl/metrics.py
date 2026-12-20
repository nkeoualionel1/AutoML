"""Étape 3 : score principal par tâche (plus grand = meilleur) et métriques détaillées."""

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from .inspection import BINARY, MULTICLASS, MULTICLASS_ONEHOT, MULTILABEL


def primary_score(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Score unique pour comparer les modèles (y au format encodé par TaskInfo)."""
    if task in (BINARY, MULTICLASS, MULTICLASS_ONEHOT):
        # Moyenne accuracy / F1 macro : l'accuracy seule favorise la classe majoritaire
        return 0.5 * accuracy_score(y_true, y_pred) + 0.5 * f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    if task == MULTILABEL:
        return 0.5 * f1_score(y_true, y_pred, average="macro", zero_division=0) + 0.5 * float(
            np.mean(y_true == y_pred)
        )
    return float(r2_score(y_true, y_pred))


def _precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Précision, rappel et F1 calculés par classe (ou par label) puis moyennés (macro)."""
    return {
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def all_metrics(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Métriques détaillées affichées par `eval()` ; `score` est le score principal de choix."""
    m: Dict[str, float] = {"score": primary_score(task, y_true, y_pred)}
    if task in (BINARY, MULTICLASS, MULTICLASS_ONEHOT):
        m["accuracy"] = float(accuracy_score(y_true, y_pred))
        m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        m.update(_precision_recall_f1(y_true, y_pred))
    elif task == MULTILABEL:
        m["subset_accuracy"] = float(accuracy_score(y_true, y_pred))
        m["label_accuracy"] = float(np.mean(y_true == y_pred))
        m.update(_precision_recall_f1(y_true, y_pred))
    else:
        mse = float(mean_squared_error(y_true, y_pred))
        variance = float(np.mean((y_true - np.mean(y_true)) ** 2))
        m["r2"] = float(r2_score(y_true, y_pred))
        m["mse"] = mse
        m["rmse"] = float(np.sqrt(mse))
        m["mae"] = float(mean_absolute_error(y_true, y_pred))
        # Erreur quadratique relative : MSE / variance de la cible (= 1 - R², plus bas = mieux)
        m["rse"] = mse / variance if variance > 0 else float("nan")
    return m
