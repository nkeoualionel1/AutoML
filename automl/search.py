"""Étapes 3-5 : candidats, Optuna, ensemble et modèle final, planifiés sur les coûts estimés (reproductible)."""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import optuna

from .config import RANDOM_STATE, ResourceConfig, TimeBudget
from .inspection import DataProfile, TaskInfo
from .metrics import all_metrics
from .models import data_shape, get_candidates, no_space, rows_within
from .selection import (
    CV_FOLDS, AveragingEnsemble, Evaluator, Result, choose_cv, greedy_ensemble, stack_rows,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Part du budget (coûts estimés cumulés) autorisée à la fin de chaque phase ; le reste sert de marge
SCREEN_SHARE = 0.45  # phase 1 : chaque candidat avec ses réglages par défaut
HPO_SHARE = 0.65     # phase 2 : + essais Optuna
FINAL_SHARE = 0.80   # phase 4 : + réentraînement final sur train + valid
MIN_ROWS = 500       # en dessous, un modèle n'est pas essayé (sauf le premier)
MAX_TUNED = 2        # nombre de candidats optimisés par Optuna (les meilleurs)
ENSEMBLE_ROUNDS = 10 # tours de la sélection gloutonne d'ensemble (= modèles moyennés, répétitions comprises)


@dataclass
class SearchResult:
    """Ce que la recherche renvoie à AutoML."""

    model: Any
    metrics: Dict[str, Any]
    leaderboard: List[dict] = field(default_factory=list)


class ModelSearch:
    """Recherche du meilleur modèle (ou ensemble) dans le budget temps."""

    def __init__(self, task: TaskInfo, profile: DataProfile, config: ResourceConfig,
                 timer: TimeBudget, splits: dict):
        self.task = task
        self.profile = profile
        self.config = config
        self.timer = timer
        self.splits = splits
        self.budget = config.time_budget
        self.leaderboard: List[dict] = []  # un dict par modèle essayé + métriques de validation
        self.planned = 0.0                 # somme des coûts estimés déjà engagés



    def run(self) -> SearchResult:
        Xt_train, y_train = self.splits["train"]
        Xt_valid, y_valid = self.splits["valid"]
        self.shape = data_shape(Xt_train, self.task, self.config.n_jobs)
        candidates = get_candidates(self.profile, self.config.n_jobs)
        n_all = Xt_train.shape[0] + Xt_valid.shape[0]
        use_cv = choose_cv(candidates, self.shape, n_all, SCREEN_SHARE * self.budget)
        ev = Evaluator(self.task, Xt_train, y_train, Xt_valid, y_valid, use_cv)
        print(f"[AutoML] Validation : {f'croisée en {CV_FOLDS} plis' if ev.use_cv else 'simple'}")

        results = self._screen_candidates(ev, candidates)
        if not results:
            raise RuntimeError("Aucun modèle n'a pu être entraîné.")
        results += self._tune_with_optuna(ev, results)
        winner = self._try_ensembles(ev, results)
        model, metrics = self._fit_final(ev, winner)
        return SearchResult(model, metrics, self.leaderboard)



    def _run(self, ev: Evaluator, cand, params, rows, estimate, label) -> Optional[Result]:
        """Évalue un candidat, l'ajoute au leaderboard, renvoie None en cas d'échec."""
        start = time.perf_counter()
        try:
            res = ev.evaluate(cand, params, rows)
        except Exception as exc:  # un modèle qui échoue ne doit pas arrêter fit()
            print(f"[AutoML] {label} a échoué : {exc}")
            return None
        res.name, res.estimated_s, res.duration_s = label, estimate, time.perf_counter() - start
        self.leaderboard.append({"model": label, "rows": rows, "estimated_s": estimate,
                                 "duration_s": res.duration_s, **res.metrics})
        sub = "" if rows == ev.n_max else f", {rows}/{ev.n_max} lignes"
        print(f"[AutoML]   {label:34s} score = {res.score:.4f} "
              f"({res.duration_s:.1f}s, estimé {estimate:.1f}s{sub})")
        return res



    def _screen_candidates(self, ev: Evaluator, candidates) -> List[Result]:
        """Phase 1 : chaque candidat avec ses réglages par défaut."""
        results = []
        for cand in candidates:
            left = SCREEN_SHARE * self.budget - self.planned
            rows = rows_within(lambda n: ev.cost(cand, self.shape, n), ev.n_max, left, MIN_ROWS)
            if ev.use_cv and rows < ev.n_max:
                rows = 0  # en validation croisée, on garde toutes les lignes ou on saute
            if rows == 0:
                if results:
                    print(f"[AutoML] Budget temps : {cand.name} non essayé")
                    continue
                rows = min(MIN_ROWS, ev.n_max)  # le premier candidat est toujours essayé
            estimate = ev.cost(cand, self.shape, rows)
            if results and not self.timer.has_time(needed=estimate):
                print(f"[AutoML] Arrêt de sécurité : plus assez de temps pour {cand.name}")
                break
            self.planned += estimate
            res = self._run(ev, cand, {}, rows, estimate, cand.name)
            if res is not None:
                results.append(res)
        return results



    def _tune_with_optuna(self, ev: Evaluator, screened: List[Result]) -> List[Result]:
        """Phase 2 : Optuna sur les meilleurs candidats, chaque essai seulement si son coût estimé tient dans le budget."""
        n_trials = self.config.n_trials
        tunable = [r for r in sorted(screened, key=lambda r: -r.score) if r.cand.space is not no_space]
        tunable = tunable[:MAX_TUNED]
        if n_trials <= 0 or not tunable:
            return []
        # Les essais sont répartis entre les candidats optimisés (le meilleur d'abord)
        per_model = [n_trials // len(tunable) + (1 if i < n_trials % len(tunable) else 0)
                     for i in range(len(tunable))]
        tuned = []
        for base, trials in zip(tunable, per_model):
            if trials == 0:
                continue
            cand, rows = base.cand, base.rows
            best: List[Result] = []

            def objective(trial):
                params = cand.space(trial, self.shape)
                estimate = ev.cost(cand, self.shape, rows, params)
                if (self.planned + estimate > HPO_SHARE * self.budget
                        or not self.timer.has_time(needed=estimate)):
                    trial.study.stop()  # plus de budget : on arrête cette étude
                    raise optuna.TrialPruned()
                self.planned += estimate
                res = self._run(ev, cand, params, rows, estimate, f"{cand.name} (optuna #{trial.number})")
                if res is None:
                    raise optuna.TrialPruned()
                if not best or res.score > best[0].score:
                    best[:] = [res]
                return res.score

            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
            study.optimize(objective, n_trials=trials)
            if best and best[0].score > base.score:
                tuned.append(best[0])
                print(f"[AutoML] Optuna améliore {cand.name} : {base.score:.4f} -> {best[0].score:.4f}")
        return tuned



    def _try_ensembles(self, ev: Evaluator, results: List[Result]):
        """Phase 3 : ensemble glouton, gardé s'il bat le meilleur modèle seul ; renvoie (score, nom, membres, poids, métriques)."""
        best_single = max(results, key=lambda r: r.score)
        winner = (best_single.score, best_single.name, [best_single], [1], best_single.metrics)
        # Les modèles qui donnent des probabilités, du meilleur au moins bon
        pool = [r for r in sorted(results, key=lambda r: -r.score) if r.soft is not None]
        if len(pool) < 2:
            return winner
        score, members, weights, metrics = greedy_ensemble(ev, pool, ENSEMBLE_ROUNDS)
        if len(members) < 2:
            return winner  # le meilleur « ensemble » n'est qu'un modèle seul
        label = "ensemble(" + " + ".join(
            m.name if w == 1 else f"{m.name} x{w}" for m, w in zip(members, weights)) + ")"
        self.leaderboard.append({"model": label, "rows": max(m.rows for m in members),
                                 "estimated_s": 0.0, "duration_s": 0.0, **metrics})
        print(f"[AutoML]   {label} score = {score:.4f}")
        if score > winner[0]:
            winner = (score, label, members, weights, metrics)
        return winner



    def _fit_final(self, ev: Evaluator, winner):
        """Phase 4 : réentraîne le gagnant sur train + valid si le budget le permet, puis le note sur le test interne."""
        score, name, members, weights, valid_metrics = winner
        X_all = stack_rows(self.splits["train"][0], self.splits["valid"][0])
        y_all = np.concatenate([self.splits["train"][1], self.splits["valid"][1]])
        n_all = X_all.shape[0]

        def refit_cost(n):
            return sum(m.cand.estimate(self.shape, n, m.params) for m in members)

        left = max(FINAL_SHARE * self.budget - self.planned, 0.0)
        rows = rows_within(refit_cost, n_all, left, MIN_ROWS)
        have_models = all(m.model is not None for m in members)
        if rows == n_all and self.timer.has_time(needed=refit_cost(n_all)):
            models = [m.cand.build(m.params).fit(X_all, y_all) for m in members]
        elif have_models:
            models = [m.model for m in members]  # déjà entraînés sur le train : on les garde
        else:
            # Validation croisée sans modèle gardé : entraînement sur ce qui tient dans le budget
            rows = rows or min(MIN_ROWS, n_all)
            models = [m.cand.build(m.params).fit(X_all[:rows], y_all[:rows]) for m in members]

        model = models[0] if len(models) == 1 else AveragingEnsemble(models, self.task, weights)
        # Métriques honnêtes : le test interne n'a servi à aucun choix
        Xt_test, y_test = self.splits["test"]
        metrics = {f"valid_{k}": v for k, v in valid_metrics.items()}
        metrics.update({f"test_{k}": v for k, v in
                        all_metrics(self.task.task, y_test, model.predict(Xt_test)).items()})
        metrics["model"] = name
        metrics["validation"] = f"croisée ({CV_FOLDS} plis)" if ev.use_cv else "simple"
        print(f"[AutoML] Modèle retenu : {name} (fit total {self.timer.elapsed:.1f}s)")
        return model, metrics
