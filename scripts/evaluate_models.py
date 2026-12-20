"""Entraîne l'AutoML sur chaque jeu et affiche le score de chaque modèle essayé.

Rôle : mesurer les performances de bout en bout (étape 3 et suivantes). Pour
chaque jeu, affiche les modèles essayés, leurs métriques de validation (accuracy,
précision, rappel, F1 en classification ; R², MSE, RMSE, MAE, RSE en régression),
leur durée, le nombre de lignes utilisées, puis les métriques du modèle retenu sur
le test interne.

Deux scores à ne pas confondre :
- valid_score : mesuré sur la validation (ou en validation croisée). Il sert à
  CHOISIR le modèle, donc il est légèrement optimiste ;
- test_score : mesuré sur le test interne, jamais utilisé pour choisir. C'est
  l'estimation honnête de la performance attendue ; seul le modèle retenu en a.
Le score est la moyenne accuracy / F1 macro en classification, le R² en régression.

Avec --csv x.csv, un seul fichier : une ligne par modèle essayé (jeu, tâche,
modèle, score de validation, 7 métriques de validation, durée, lignes). La
ligne du modèle retenu (selected = True) porte aussi son test_score.
Les 7 métriques sont mesurées sur la validation (là où chaque modèle est noté) :
accuracy, precision, rappel, f1 en classification ; rmse, rse, mae en régression.
Une case reste vide quand la métrique ne s'applique pas à la tâche.

Quand l'utiliser :
- avant / après une modification de automl/models.py ou de la sélection du
  modèle (hyperparamètres, Optuna, ensembling) : on enregistre les scores dans
  benchmarks/, on modifie, on relance et on compare les deux fichiers CSV ;
- sur Skinner, pour vérifier que le budget temps est respecté sur la vraie machine.

Usage (depuis la racine du projet) :
    python scripts/evaluate_models.py                       # les 6 jeux de dataset/
    python scripts/evaluate_models.py data_B data_D         # seulement certains jeux
    python scripts/evaluate_models.py --budget 60 --csv benchmarks/step4.csv
    python scripts/evaluate_models.py --budget 60 --csv     # nom automatique dans benchmarks/

Le budget temps (secondes par jeu) et le nombre de cœurs passent par les mêmes
variables d'environnement que lors de l'évaluation officielle.
"""

import argparse
import contextlib
import csv
import io
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

# Colonnes de métriques du CSV : nom de colonne -> clés possibles dans le leaderboard
# (en multi-label, l'accuracy est l'accuracy par label : la part de labels bien prédits)
CSV_METRICS = {
    "accuracy": ("accuracy", "label_accuracy"),
    "precision": ("precision_macro",),
    "rappel": ("recall_macro",),
    "f1": ("f1_macro",),
    "rmse": ("rmse",),
    "rse": ("rse",),
    "mae": ("mae",),
}

# Noms courts des métriques détaillées du test (affichage console)
SHORT_NAMES = {"balanced_accuracy": "bal_acc", "precision_macro": "precision",
               "recall_macro": "rappel", "f1_macro": "f1", "subset_accuracy": "subset_acc",
               "label_accuracy": "label_acc"}


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", help="noms des jeux (par défaut : tous)")
    parser.add_argument("--folder", default=os.path.join(root, "dataset"))
    parser.add_argument("--budget", type=float, default=120, help="AUTOML_TIME_BUDGET par jeu (s)")
    parser.add_argument("--n-jobs", type=int, default=2, help="AUTOML_N_JOBS")
    parser.add_argument("--csv", nargs="?", const="auto",
                        help="fichier CSV où enregistrer les résultats ; seul, "
                             "benchmarks/results_<budget>s_<date>.csv")
    args = parser.parse_args()
    if args.csv == "auto":
        args.csv = os.path.join(os.path.abspath(root), "benchmarks",
                                f"results_{args.budget:g}s_{time.strftime('%Y%m%d_%H%M')}.csv")

    # À fixer avant l'import d'automl (limitation des threads natifs)
    os.environ["AUTOML_TIME_BUDGET"] = str(args.budget)
    os.environ["AUTOML_N_JOBS"] = str(args.n_jobs)
    import automl

    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        sys.exit(f"Dossier de données introuvable : {folder}\n"
                 "Copiez les jeux (data_A ... data_F) dans dataset/ à la racine du projet, "
                 "ou indiquez leur emplacement avec --folder "
                 "(sur Skinner : --folder /info/corpus/ChallengeMachineLearning).")
    names = args.datasets or sorted(
        n for n in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, n))
        and any(f.endswith(".data") for f in os.listdir(os.path.join(folder, n)))
    )

    rows, retained = [], []
    for name in names:
        print(f"\n=== {name} === (budget {args.budget:.0f} s, {args.n_jobs} cœurs)")
        start = time.perf_counter()
        m = automl.AutoML()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m.fit(os.path.join(folder, name))
        except Exception as e:
            print(f"   fit a planté : {type(e).__name__}: {e}")
            continue
        elapsed = time.perf_counter() - start

        print(f"  Tâche : {m.task.task}   (validation {m.metrics['validation']})")
        width = max(24, *(len(r["model"]) for r in m.leaderboard))
        print(f"  {'modèle':{width}s} {'score valid':>11s} {'durée':>7s} {'lignes':>7s}")
        for r in m.leaderboard:
            mark = "  <- retenu" if r["model"] == m.metrics["model"] else ""
            print(f"  {r['model']:{width}s} {r['score']:11.4f} {r['duration_s']:6.1f}s {r['rows']:>7}{mark}")
        details = test_details(m.metrics)
        print(f"  Test interne du modèle retenu : score {m.metrics['test_score']:.4f}  ({details})")
        print(f"  fit total : {elapsed:.1f} s")

        # Une ligne par modèle essayé ; seul le modèle retenu a un score de test interne
        for r in m.leaderboard:
            selected = r["model"] == m.metrics["model"]
            rows.append({"dataset": name, "task": m.task.task, "model": r["model"],
                         "selected": selected, "valid_score": round(r["score"], 4),
                         "test_score": round(m.metrics["test_score"], 4) if selected else "",
                         **csv_metrics(r),
                         "duration_s": round(r["duration_s"], 1), "rows": r["rows"]})
        retained.append((name, m.task.task, m.metrics))

    print("\n" + "=" * 60 + "\nRÉSUMÉ (modèle retenu par jeu)")
    for name, task, metrics in retained:
        print(f"  {name:8s} {task:18s} valid={metrics['valid_score']:.4f} "
              f"test={metrics['test_score']:.4f}  {metrics['model']}")

    if args.csv and rows:
        write_csv(args.csv, rows)
        print(f"\nRésultats enregistrés dans {args.csv}")


def csv_metrics(result: dict) -> dict:
    """Les 7 métriques de validation d'un modèle ; vide si elle ne s'applique pas à la tâche."""
    out = {}
    for column, keys in CSV_METRICS.items():
        value = next((result[k] for k in keys if k in result), None)
        out[column] = round(value, 4) if isinstance(value, float) else ""
    return out


def test_details(metrics: dict) -> str:
    """Métriques détaillées du test interne en une seule chaîne (affichage console)."""
    return " ; ".join(f"{SHORT_NAMES.get(k[5:], k[5:])}={v:.4f}" for k, v in metrics.items()
                      if k.startswith("test_") and k != "test_score" and isinstance(v, float))


def write_csv(path: str, rows: list) -> None:
    """Écrit les lignes dans un CSV (toutes les lignes ont les mêmes colonnes)."""
    fields = list(rows[0])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
