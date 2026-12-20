"""Entraîne l'AutoML sur chaque jeu et affiche le score de chaque modèle essayé.

Rôle : mesurer les performances de bout en bout (étape 3 et suivantes). Pour
chaque jeu, affiche les modèles essayés, leurs métriques de validation (accuracy,
précision, rappel, F1 en classification ; R², MSE, RMSE, MAE, RSE en régression),
leur durée, le nombre de lignes utilisées, puis les métriques du modèle retenu sur
le test interne.

Deux familles de scores à ne pas confondre :
- valid_* : mesurés sur la validation (ou en validation croisée). Ils servent à
  CHOISIR le modèle, donc ils sont légèrement optimistes ;
- test_*  : mesurés sur le test interne, jamais utilisé pour choisir. C'est
  l'estimation honnête de la performance attendue ; seul le modèle retenu en a.
`score` est le score principal de choix : moyenne accuracy / F1 macro en
classification, R² en régression.

Avec --csv x.csv, deux fichiers : x.csv (une ligne par modèle essayé) et
x_summary.csv (une ligne par jeu : modèle retenu, valid_* et test_*).

Quand l'utiliser :
- avant / après une modification de automl/models.py ou de la sélection du
  modèle (hyperparamètres, Optuna, ensembling) : on enregistre les scores dans
  benchmarks/, on modifie, on relance et on compare les deux CSV ;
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

# Clés du leaderboard qui ne sont pas des métriques
INFO_KEYS = ("model", "rows", "estimated_s", "duration_s")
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

    rows, summary = [], []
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
        # Métriques de la tâche (accuracy, précision… ou r2, rmse…), sans le score principal
        keys = [k for k in m.leaderboard[0] if k not in INFO_KEYS and k != "score"]
        width = max(24, *(len(r["model"]) for r in m.leaderboard))
        print(f"  {'modèle':{width}s} {'score':>7s} " + " ".join(f"{short(k):>9s}" for k in keys)
              + f" {'durée':>7s} {'lignes':>7s}")
        for r in m.leaderboard:
            mark = "  <- retenu" if r["model"] == m.metrics["model"] else ""
            print(f"  {r['model']:{width}s} {r['score']:7.4f} " + " ".join(f"{r[k]:9.4f}" for k in keys)
                  + f" {r['duration_s']:6.1f}s {r['rows']:>7}{mark}")
        test = {k[5:]: v for k, v in m.metrics.items() if k.startswith("test_")}
        print("  Test interne du modèle retenu : "
              + ", ".join(f"{k}={v:.4f}" for k, v in test.items()))
        print(f"  fit total : {elapsed:.1f} s")

        # Un modèle par ligne : ses métriques de validation (valid_*) ; seul le modèle
        # retenu a aussi des métriques de test interne (test_*), vides pour les autres
        for r in m.leaderboard:
            selected = r["model"] == m.metrics["model"]
            row = {"dataset": name, "task": m.task.task, "model": r["model"], "selected": selected,
                   "rows": r["rows"], "duration_s": round(r["duration_s"], 1),
                   "estimated_s": round(r["estimated_s"], 1)}
            row.update({f"valid_{k}": round(v, 4) for k, v in r.items() if k not in INFO_KEYS})
            if selected:
                row.update({f"test_{k}": round(v, 4) for k, v in test.items()})
            rows.append(row)
        summary.append({"dataset": name, "task": m.task.task, "model": m.metrics["model"],
                        "validation": m.metrics["validation"], "fit_s": round(elapsed, 1),
                        **{k: round(v, 4) for k, v in m.metrics.items() if isinstance(v, float)}})

    print("\n" + "=" * 60 + "\nRÉSUMÉ (modèle retenu par jeu, métriques du test interne)")
    for s in summary:
        test = ", ".join(f"{k[5:]}={v:.4f}" for k, v in s.items()
                         if k.startswith("test_") and k != "test_score")
        print(f"  {s['dataset']:8s} {s['task']:18s} {s['model']}\n"
              f"           score valid={s['valid_score']:.4f} test={s['test_score']:.4f} | {test}")

    if args.csv and rows:
        write_csv(args.csv, rows)
        base, ext = os.path.splitext(args.csv)
        write_csv(f"{base}_summary{ext or '.csv'}", summary)
        print(f"\nRésultats enregistrés dans {args.csv} (tous les modèles) "
              f"et {base}_summary{ext or '.csv'} (modèle retenu par jeu)")


def short(key: str) -> str:
    """Nom de colonne court pour l'affichage console."""
    return SHORT_NAMES.get(key, key)[:9]


def write_csv(path: str, rows: list) -> None:
    """Écrit des lignes aux colonnes différentes (selon la tâche) : cases vides si absentes."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
