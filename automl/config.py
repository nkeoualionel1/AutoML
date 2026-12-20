"""Ressources du challenge (AUTOML_TIME_BUDGET, AUTOML_N_JOBS, AUTOML_N_TRIALS, lues au fit) et reproductibilité."""

import os
import random
import time
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

# Graine unique utilisée partout pour garantir la reproductibilité
RANDOM_STATE = 42


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def native_threads(n_jobs: int) -> threadpool_limits:
    """Limite OpenMP / BLAS à n_jobs dans un bloc `with` (marche même si AUTOML_N_JOBS est fixé après l'import)."""
    return threadpool_limits(limits=max(1, n_jobs))


def set_seed(seed: int = RANDOM_STATE) -> int:
    """Fixe toutes les graines (Python, NumPy, hachage) pour la reproductibilité."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


@dataclass(frozen=True)
class ResourceConfig:
    """Ressources allouées au pipeline, lues depuis l'environnement."""

    time_budget: float
    n_jobs: int
    n_trials: int

    @classmethod
    def from_env(cls) -> "ResourceConfig":
        return cls(
            time_budget=max(1.0, _env_float("AUTOML_TIME_BUDGET", 600.0)),
            n_jobs=max(1, _env_int("AUTOML_N_JOBS", 1)),  # -1 ou 0 -> 1 cœur
            n_trials=max(0, _env_int("AUTOML_N_TRIALS", 20)),
        )


class TimeBudget:
    """Chronomètre du budget temps de `fit`."""

    def __init__(self, total: float) -> None:
        self.total = max(1.0, float(total))
        self.start = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    @property
    def remaining(self) -> float:
        return max(0.0, self.total - self.elapsed)

    def has_time(self, needed: float = 0.0, margin: float = 2.0) -> bool:
        """Vrai s'il reste au moins `needed` secondes en plus de la marge de sécurité."""
        return self.remaining - margin >= needed
