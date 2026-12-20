"""Interface du sujet (fit, eval, predict) : enchaîne prepare (étapes 1-2) et search.py (étapes 3-5)."""

import numpy as np

from .config import ResourceConfig, TimeBudget, native_threads, set_seed
from .data import load_dataset, split_data
from .inspection import DataProfile, TaskInfo, detect_task, inspect_data
from .preprocessing import build_preprocessor
from .search import ModelSearch


class AutoML:
    """Pipeline AutoML : inspection -> prétraitement -> modèles, Optuna et ensembling sous budget temps."""

    def __init__(self):
        self.model = None
        self.task = None
        self.profile = None
        self.preprocessor = None
        self.splits = None
        self.config = None
        self.feature_meta = None
        self.leaderboard = []  # un dict par modèle essayé : model, rows, estimated_s, duration_s + métriques de validation
        self.metrics = {}

    def fit(self, data_dest: str) -> "AutoML":
        print(f"[AutoML] Entraînement sur {data_dest}...")
        # Ressources lues à chaque fit (l'évaluateur peut les changer entre deux appels)
        self.config = ResourceConfig.from_env()
        with native_threads(self.config.n_jobs):
            self.prepare(data_dest, self.config)
            # Étapes 3 à 5 : candidats, Optuna, ensembling, puis réentraînement sur train + valid
            found = ModelSearch(self.task, self.profile, self.config, self.timer, self.splits).run()
        self.model, self.metrics, self.leaderboard = found.model, found.metrics, found.leaderboard
        return self

    def prepare(self, data_dest: str, config: ResourceConfig = None) -> "AutoML":
        """Étapes 1-2 seules (chargement, inspection, découpage, prétraitement), sans entraîner de modèle."""
        self.config = config or ResourceConfig.from_env()
        set_seed()
        self.timer = TimeBudget(self.config.time_budget)
        ds = load_dataset(data_dest)
        self.feature_meta = ds.meta  # pour relire le test exactement comme le train

        # Étape 1 : détection de la tâche (sur tout y), découpage, puis inspection
        self.task = detect_task(ds.y)
        stratify = self.task.stratify_labels(self.task.encode_y(ds.y))
        X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(ds.X, ds.y, stratify)

        # Le profil est calculé sur le train seulement (pas de fuite de données)
        self.profile = inspect_data(X_train, ds.types, y_train, task=self.task)
        y_train, y_valid, y_test = (self.task.encode_y(y) for y in (y_train, y_valid, y_test))
        print(f"[AutoML] Jeu {ds.name} :\n{self.profile.summary()}")

        # Étape 2 : prétraitement ajusté sur le train, appliqué au valid / test
        self.preprocessor = build_preprocessor(self.profile)
        Xt_train = self.preprocessor.fit_transform(X_train, y_train)
        self.splits = {
            "train": (Xt_train, y_train),
            "valid": (self.preprocessor.transform(X_valid), y_valid),
            "test": (self.preprocessor.transform(X_test), y_test),
        }
        print(f"[AutoML] Après prétraitement : {Xt_train.shape[1]} variables")
        return self

    def eval(self) -> dict:
        """Affiche et renvoie les métriques de validation et du test interne."""
        if self.model is None:
            raise RuntimeError("Appelez fit() avant eval().")
        print("[AutoML] Évaluation...")
        for k, v in self.metrics.items():
            print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
        return dict(self.metrics)

    def predict(self, test_dest: str) -> np.ndarray:
        """Prédit sur `<test_dest>/<nom>.data`, au format exact du fichier `.solution`."""
        if self.model is None:
            raise RuntimeError("Appelez fit() avant predict().")
        print(f"[AutoML] Prédiction sur {test_dest}...")
        ds = load_dataset(test_dest, meta=self.feature_meta)  # relu comme le train
        with native_threads(self.config.n_jobs):
            return self.task.decode_y(self.model.predict(self.preprocessor.transform(ds.X)))


# Instance singleton pour l'interface module (automl.fit, automl.eval, automl.predict)
_default_instance = AutoML()

def fit(data_dest: str) -> AutoML:
    return _default_instance.fit(data_dest)

def eval() -> dict:
    return _default_instance.eval()

def predict(test_dest: str) -> np.ndarray:
    return _default_instance.predict(test_dest)

__all__ = ["AutoML", "fit", "eval", "predict", "DataProfile", "TaskInfo"]
