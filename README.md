# AutoML – Machine Learning Challenge

Projet AAG (Méthodologie IA et méthodes classiques) – M1 Informatique parcours IA, Le Mans Université.

Pipeline AutoML qui prépare les données, compare plusieurs modèles scikit-learn sous un budget temps, optimise leurs hyperparamètres avec Optuna, combine les meilleurs et prédit sur des jeux de données inconnus.

## Équipe

- `NKEOUA MBEMBA Lionel Sachat`
- `AMINE MOULAI`
- `FARACH Zakaria`

**Enseignants référents :** Aghilas Sini, Théo Mariotte, Nicolas Dugué

## Installation

```bash
pip install .
```

Installation complète (venv, Windows / Linux / Skinner, tests) : voir le [guide pas à pas](#guide-pas-à-pas--de-linstallation-aux-métriques) plus bas.

## Utilisation

```python
import automl

automl.fit("/path/to/data")      # charge, inspecte, prétraite, choisit et entraîne le modèle
automl.eval()                    # affiche et renvoie les métriques (validation + test interne)
preds = automl.predict("/path/to/test")   # même forme que le fichier .solution
```

Ressources lues à chaque `fit` (variables d'environnement imposées par le sujet) :

| Variable | Rôle | Défaut |
| --- | --- | --- |
| `AUTOML_TIME_BUDGET` | temps maximal d'un `fit` (secondes) | 600 |
| `AUTOML_N_JOBS` | nombre de cœurs (`-1` est ramené à 1) | 1 |
| `AUTOML_N_TRIALS` | nombre maximal d'essais Optuna, répartis entre les 2 meilleurs modèles (étape 4) | 20 |

### D'où viennent les valeurs de budget ?

**Le sujet ne fixe aucune valeur** : il indique simplement que le budget est transmis par `AUTOML_TIME_BUDGET` et que `fit` doit le respecter. Toutes les valeurs ci-dessous sont **des choix de l'équipe**.

| Valeur | Fichier et ligne | Rôle |
| --- | --- | --- |
| 600 s | [automl/config.py, ligne 65](automl/config.py#L65) | budget par défaut, utilisé **seulement si** `AUTOML_TIME_BUDGET` n'est pas définie |
| 45 % / 65 % / 80 % | [automl/search.py, lignes 34-36](automl/search.py#L34-L36) (`SCREEN_SHARE`, `HPO_SHARE`, `FINAL_SHARE`) | coût estimé cumulé autorisé après chaque phase : candidats par défaut / + essais Optuna / + réentraînement final ; le reste couvre le chargement, le prétraitement et la marge |
| 120 s | [scripts/evaluate_models.py, ligne 39](scripts/evaluate_models.py#L39) | budget par défaut du script d'évaluation (option `--budget`) |
| 8 s | [tests/test_automl_contract.py, ligne 27](tests/test_automl_contract.py#L27) | budget des tests du contrat (petits jeux, pour que les tests restent rapides) |
| 15 s / 60 s | [tests/test_model_selection.py, lignes 42 et 61](tests/test_model_selection.py#L42) | budget du test « `fit` respecte le budget » / du test « Optuna respecte `AUTOML_N_TRIALS` » |
| 45 s | [tests/test_config.py, ligne 16](tests/test_config.py#L16) | valeur quelconque pour vérifier que la variable est bien lue |

Pour tester le budget avec une autre valeur :

```bash
python scripts/evaluate_models.py --budget 300 --n-jobs 4      # via le script
AUTOML_TIME_BUDGET=300 python -c "import automl; automl.fit('dataset/data_E'); automl.eval()"   # Linux
```

```powershell
$env:AUTOML_TIME_BUDGET = "300"    # Windows : vaut pour tout le terminal
```

## Données

Sur le cluster Skinner : `/info/corpus/ChallengeMachineLearning`

Pour travailler en local, copiez ce dossier dans `dataset/` à la racine du projet. `dataset/` est **ignoré par git** : `data_C.data` fait 65 Mo, alors que le sujet interdit tout fichier de plus de 5 Mo dans le dépôt.

Chaque jeu contient trois fichiers :

- `<nom>.data` : les variables d'entrée X (format dense, ou creux `indice:valeur` pour `data_F`)
- `<nom>.type` : le type de chaque colonne (`Numerical`, `Categorical`, `Binary`)
- `<nom>.solution` : les cibles y (absent du dossier de test au moment de `predict`)

| Jeu      | Lignes | Variables | Types de colonnes               | Tâche                               |
|----------|-------:|----------:|---------------------------------|-------------------------------------|
| `data_A` | 34 190 |        24 | 11 numériques, 13 catégorielles | Multi-label (3 labels binaires)     |
| `data_B` |  5 000 |        16 | 16 numériques                   | Régression                          |
| `data_C` | 15 000 |     1 568 | 1 568 numériques                | Multiclasse one-hot (10 classes)    |
| `data_D` |  2 984 |       144 | 8 numériques, 136 binaires      | Classification binaire (équilibrée) |
| `data_E` |  3 140 |       259 | 259 numériques                  | Classification binaire (équilibrée) |
| `data_F` | 13 142 |    61 188 | 61 188 numériques (creux)       | Multiclasse one-hot (20 classes)    |

---

## Guide pas à pas : de l'installation aux métriques

Toutes les commandes se lancent **depuis la racine du projet** (le dossier qui contient `pyproject.toml`). Suivez les étapes dans l'ordre la première fois. Ensuite, seules les étapes 5 à 8 sont à refaire après chaque modification du code.

### Étape 1 – Récupérer le projet

```bash
git clone https://github.com/nkeoualionel1/AutoML.git
cd AutoML
```

Si vous avez déjà le projet, récupérez la dernière version avec `git pull`.

### Étape 2 – Créer l'environnement et installer le package

#### Windows (PowerShell)

```powershell
python -m venv automl_env
.\automl_env\Scripts\python.exe -m pip install . pytest
```

Pour taper simplement `python` au lieu de `.\automl_env\Scripts\python.exe`, activez le venv dans chaque nouveau terminal :

```powershell
.\automl_env\Scripts\Activate.ps1          # l'invite doit commencer par (automl_env)
```

Si PowerShell refuse (« l'exécution de scripts est désactivée »), lancez une fois `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Si `python` répond `No module named 'scipy'`, c'est que le venv n'est pas activé dans ce terminal.

#### Linux / Skinner

```bash
bash scripts/setup_autoML.bash             # crée automl_env et installe les packages autorisés
source ./automl_env/bin/activate
pip install . pytest
```

Dans la suite du guide, `python` désigne le Python du venv.

### Étape 3 – Vérifier l'environnement

```bash
python check_autoML.py
```

Le script liste les packages autorisés installés et signale tout package interdit (torch, xgboost…). Il vérifie aussi les outils des notebooks et de l'exploration (matplotlib, seaborn, plotext, visidata, ipykernel), que seul `setup_autoML.bash` installe. Après l'installation Windows de l'étape 2, ces cinq outils apparaissent en ✗ et le script conclut « Des problèmes ont été détectés » : cela n'empêche **pas** d'utiliser le package ni de lancer les étapes 5 à 9. Pour les notebooks, installez-les avec :

```powershell
.\automl_env\Scripts\python.exe -m pip install matplotlib seaborn ipykernel plotext visidata
```

Ce qui compte, c'est la partie « packages INTERDITS » : elle doit être entièrement conforme.

### Étape 4 – Récupérer les données

Sur Skinner, les données sont dans `/info/corpus/ChallengeMachineLearning` : il suffit de passer ce chemin aux scripts avec `--folder` (étapes 6 et 7).

En local, copiez-les dans un dossier `dataset/` à la racine du projet, par exemple depuis Skinner :

```bash
scp -r <login>@<adresse-de-skinner>:/info/corpus/ChallengeMachineLearning ./dataset
```

Remplacez `<login>` et `<adresse-de-skinner>` par vos identifiants de connexion au cluster.

On doit obtenir `dataset/data_A/`, …, `dataset/data_F/`. Ce dossier est **ignoré par git** : `data_C.data` fait 65 Mo, alors que le sujet interdit tout fichier de plus de 5 Mo dans le dépôt.

### Étape 5 – Lancer les tests automatiques (`pytest`)

```bash
python -m pytest tests                     # résumé attendu : "30 passed"
python -m pytest tests -v                  # le détail, test par test
python -m pytest tests/test_automl_contract.py   # un seul fichier
```

Les tests créent leurs propres petits jeux de données à la volée, dans un dossier temporaire du système : ils n'ont pas besoin de `dataset/` et prennent environ 2 minutes. **Tout doit être vert avant de passer à la suite**, et avant chaque commit ou fusion de branche. Chaque fichier explique en en-tête son rôle et quand le lancer :

| Fichier | Ce qu'il vérifie |
| --- | --- |
| `tests/test_data.py` | chargement et pièges du test (`?`, texte, colonnes en moins, indices creux), découpage |
| `tests/test_inspection.py` | détection des 6 types de tâches, aller-retour de la cible, stratification |
| `tests/test_preprocessing.py` | prétraitement face aux valeurs extrêmes (colonne vide, `inf`, modalité inconnue) |
| `tests/test_config.py` | lecture de `AUTOML_*` au moment du `fit` |
| `tests/test_compliance.py` | règles du sujet : imports interdits, `n_jobs=-1`, fichiers > 5 Mo |
| `tests/test_automl_contract.py` | `fit` / `eval` / `predict` de bout en bout sur toutes les tâches |
| `tests/test_model_selection.py` | budget respecté, choix reproductible, limite d'essais Optuna, ensemble, `class_weight`, cible en log |

Si un test échoue, pytest affiche son nom et la ligne qui ne passe pas (`FAILED tests/...`). Il faut corriger avant de continuer.

### Étape 6 – Vérifier le prétraitement sur des jeux complets

```bash
python scripts/check_preprocessing.py --folder dataset   # nos 6 jeux -> "6/6 jeux OK"
python scripts/generate_test_datasets.py                 # une seule fois : crée test_datasets/ (20 jeux, accès Internet)
python scripts/check_preprocessing.py                    # les 20 jeux -> "20/20 jeux OK"
python scripts/check_preprocessing.py test_adult         # un seul jeu
```

Sur Skinner : `python scripts/check_preprocessing.py --folder /info/corpus/ChallengeMachineLearning`.

Pour chaque jeu, le script affiche le profil détecté (tâche, types de colonnes, valeurs manquantes, colonnes asymétriques, déséquilibre), puis une série de ✅ / ❌ : aucun NaN ni infini, format creux conservé, même largeur entre train, valid et test, décodage fidèle de la cible. Aucun modèle n'est entraîné, donc c'est rapide (environ 1 min).

### Étape 7 – Entraîner les modèles et obtenir les métriques

```bash
python scripts/evaluate_models.py --budget 60                                   # les 6 jeux, 60 s chacun
python scripts/evaluate_models.py data_E --budget 60                            # un seul jeu
python scripts/evaluate_models.py --budget 300 --csv benchmarks/mon_essai.csv   # + sauvegarde CSV
python scripts/evaluate_models.py --budget 60 --csv                            # CSV au nom automatique dans benchmarks/
```

Options : `--budget` (secondes par jeu, défaut 120), `--n-jobs` (cœurs, défaut 2), `--folder` (défaut `dataset`, ou `/info/corpus/ChallengeMachineLearning` sur Skinner). Le nombre d'essais Optuna se règle avec la variable `AUTOML_N_TRIALS` (défaut 20). Comptez au plus le budget × le nombre de jeux : 6 minutes pour les 6 jeux à 60 s.

Exemple de sortie pour `data_E` (budget 60 s, 2 cœurs). Les valeurs viennent d'une exécution réelle avant l'ajout de la précision et du rappel : relancez le script pour obtenir les vôtres.

```text
=== data_E === (budget 60 s, 2 cœurs)
  Tâche : binary   (validation simple)
  modèle                              score  accuracy   bal_acc precision    rappel        f1   durée  lignes
  logistic_regression                0.5562    ...                                               0.1s    2355
  hist_gradient_boosting (optuna #1) 0.8344    0.8344    0.8343    ...                 0.8344    5.9s    2355  <- retenu
  ...
  Test interne du modèle retenu : score=0.8630, accuracy=0.8631, balanced_accuracy=0.8630, precision_macro=..., recall_macro=..., f1_macro=0.8630
  fit total : 22.3 s

============================================================
RÉSUMÉ (modèle retenu par jeu, métriques du test interne)
  data_E   binary             hist_gradient_boosting (optuna #1)
           score valid=0.8344 test=0.8630 | accuracy=0.8631, balanced_accuracy=0.8630, precision_macro=..., recall_macro=..., f1_macro=0.8630
```

### Étape 8 – Lire les métriques

**Les lignes du tableau**, dans l'ordre où `fit` les produit :

| Lignes | Phase |
| --- | --- |
| `logistic_regression`, `random_forest`, `hist_gradient_boosting` | phase 1 : chaque modèle avec ses réglages par défaut |
| `... (optuna #N)` | phase 2 : l'essai n° N d'Optuna sur l'un des 2 meilleurs modèles |
| `ensemble(... + ...)` | phase 3 : ensemble choisi par sélection gloutonne ; `x3` = le modèle compte 3 fois dans la moyenne (durée 0 : noté sans réentraîner) |
| `<- retenu` | le gagnant, réentraîné ensuite sur train + valid si le budget le permet |

**Les colonnes :**

| Colonne | Signification |
| --- | --- |
| `score` | score principal sur la **validation** (ou en validation croisée sur les petits jeux) : c'est lui qui sert à choisir le modèle |
| `accuracy` … `f1` ou `r2` … `rse` | métriques détaillées de la tâche, sur la même validation (voir le tableau plus bas) |
| `durée` / `estimée` | temps d'entraînement réel / estimé à l'avance par la formule de coût du modèle |
| `lignes` | nombre de lignes utilisées (moins que le total si le modèle est trop coûteux pour le budget) |
| `Test interne` | métriques du modèle retenu sur une partie **jamais utilisée pour choisir** : c'est l'estimation honnête de la performance attendue sur le leaderboard |
| `fit total` | durée totale de `fit`, qui doit rester sous le budget |

**Le score principal** (plus grand = meilleur) dépend de la tâche, voir [automl/metrics.py](automl/metrics.py) :

| Tâche | Score principal | Métriques détaillées |
| --- | --- | --- |
| binaire, multiclasse | moyenne de l'accuracy et du F1 macro | accuracy, balanced_accuracy, precision_macro, recall_macro, f1_macro |
| multi-label | moyenne du F1 macro et de l'accuracy par label | subset_accuracy, label_accuracy, precision_macro, recall_macro, f1_macro |
| régression | R² | r2, mse, rmse, mae, rse |

- `precision_macro` / `recall_macro` / `f1_macro` : précision, rappel et F1 calculés pour chaque classe (ou chaque label), puis moyennés sans pondération. Une classe rare compte donc autant qu'une classe fréquente.
- `mse` : erreur quadratique moyenne. `rmse` = √mse et `mae` = erreur absolue moyenne, toutes deux dans l'unité de la cible.
- `rse` : erreur quadratique relative, soit mse / variance de la cible (= 1 − R²). 0 = parfait, 1 = pas mieux que prédire la moyenne. Pour ces quatre erreurs, plus bas = mieux.

**`valid_*` ou `test_*` ?** Chaque métrique existe en deux versions :

- `valid_<métrique>` est mesurée sur la validation. Elle sert à **choisir** le modèle (et à régler Optuna et l'ensemble), donc elle est un peu optimiste. Chaque modèle essayé en a une.
- `test_<métrique>` est mesurée sur le test interne (15 % des données mis de côté et jamais utilisés pour choisir). C'est l'estimation **honnête** de la performance sur le leaderboard. Seul le modèle retenu en a une.

`valid_score` et `test_score` sont le score principal ci-dessus : ils permettent de comparer les jeux d'un coup d'œil, et les autres colonnes en donnent le détail.

Les mêmes métriques s'obtiennent directement avec l'interface du sujet :

```python
import automl

automl.fit("dataset/data_E")   # sur Skinner : "/info/corpus/ChallengeMachineLearning/data_E"
automl.eval()
```

```text
[AutoML] Évaluation...
  valid_score                  0.8344
  valid_accuracy               0.8344
  valid_balanced_accuracy      0.8343
  valid_precision_macro        ...
  valid_recall_macro           ...
  valid_f1_macro               0.8344
  test_score                   0.8630
  test_accuracy                0.8631
  test_balanced_accuracy       0.8630
  test_precision_macro         ...
  test_recall_macro            ...
  test_f1_macro                0.8630
  model                        hist_gradient_boosting (optuna #1)
  validation                   simple
```

Les clés `valid_*` sont les métriques de validation qui servent au choix, les clés `test_*` celles du test interne. `validation` indique `simple` ou `croisée (5 plis)`.

Dans un notebook, on peut aussi explorer le détail :

```python
m = automl.AutoML().fit("../dataset/data_E")
m.leaderboard       # une ligne par modèle essayé : model, rows, estimated_s, duration_s, score…
m.profile.summary() # ce que l'inspection a détecté
```

Les notebooks [04_steps_1_2_robustness.ipynb](notebooks/04_steps_1_2_robustness.ipynb) et [05_step3_models.ipynb](notebooks/05_step3_models.ipynb) présentent ces résultats sous forme de tableaux et de graphiques.

### Étape 9 – Comparer avec les résultats précédents

Après une modification du code (nouveau modèle, autres réglages…), relancez l'étape 7 avec `--csv`, puis comparez le nouveau CSV aux références de [benchmarks/](benchmarks/) obtenues **avec le même budget** :

| Fichier | Contenu |
| --- | --- |
| [step3_reference.csv](benchmarks/step3_reference.csv) | étape 3, avant la correction du budget |
| [step3_deterministic_budget.csv](benchmarks/step3_deterministic_budget.csv) | étape 3 corrigée (60 s) |
| [step4_optuna_ensemble_60s.csv](benchmarks/step4_optuna_ensemble_60s.csv) | version actuelle, avec Optuna et ensembling (60 s) |
| [step4_optuna_ensemble_300s.csv](benchmarks/step4_optuna_ensemble_300s.csv) | version actuelle (300 s) |

Avec `--csv mon_essai.csv`, le script écrit deux fichiers :

| Fichier | Une ligne par | Colonnes |
| --- | --- | --- |
| `mon_essai.csv` | modèle essayé | `dataset`, `task`, `model`, `selected`, `rows`, `duration_s`, `estimated_s`, les `valid_*` de chaque modèle, puis les `test_*` remplis **seulement** pour le modèle retenu (`selected = True`) |
| `mon_essai_summary.csv` | jeu de données | modèle retenu, type de validation, durée du `fit`, toutes ses métriques `valid_*` et `test_*` |

Les colonnes dépendent de la tâche : une case reste vide quand la métrique ne s'applique pas (pas de `valid_r2` pour une classification, par exemple). Les anciens CSV de `benchmarks/` gardent l'ancien format (`valid_score`, `selected_test_score` = `test_score` du modèle retenu, répété sur chaque ligne).

Une modification n'est gardée que si le **test interne** (`test_score` dans `_summary.csv`) progresse, si le budget reste respecté et si `pytest` reste entièrement vert.

### Résumé des commandes

```bash
python -m pytest tests                                   # 1. rien n'est cassé ?           -> 30 passed
python scripts/check_preprocessing.py --folder dataset   # 2. prétraitement sur nos jeux  -> 6/6 jeux OK
python scripts/evaluate_models.py --budget 60 --csv benchmarks/mon_essai.csv   # 3. métriques de chaque modèle
```

---

## Avancement du projet

### 1. Mise en place de l'environnement

- [scripts/setup_autoML.bash](scripts/setup_autoML.bash) : crée le venv `automl_env`, installe uniquement les packages autorisés (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, plotext, visidata, ipykernel), vérifie l'absence des bibliothèques interdites et enregistre le kernel Jupyter.
- [check_autoML.py](check_autoML.py) : script de contrôle qui affiche la version de chaque package autorisé et alerte si un package interdit est présent (torch, tensorflow, keras, xgboost, lightgbm, catboost, requests, urllib3).

### 2. Package `automl` installable

- [pyproject.toml](pyproject.toml) : configuration du package installable (`pip install .`), Python ≥ 3.9. Seul le dossier `automl/` est installé (`include = ["automl", "automl.*"]`), et non le venv.
- [automl/\_\_init\_\_.py](automl/__init__.py) : classe `AutoML` avec `fit`, `eval`, `predict`, exposées au niveau du module via une instance unique (`automl.fit(...)`, etc.). Une méthode `prepare()` exécute seulement les étapes 1 et 2, sans entraîner de modèle.
- [.gitignore](.gitignore) : exclut le venv `automl_env/`, les données `dataset/` et `test_datasets/`, les caches et les dumps de modèles.

### 3. Exploration des données – [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb)

- Fonction de chargement universelle qui gère les matrices **denses** (`np.loadtxt`) et **creuses** au format LibSVM (`scipy.sparse.csr_matrix`).
- Tableau récapitulatif des 6 jeux (`analyze_dataset`) : dimensions, format, forme de la solution, type de problème.
- Visualisation des cibles : distribution des valeurs (`data_B`), répartition des classes (`data_D`, `data_C`), fréquence des labels (`data_A`).
- Points clés retenus :
  - il faut manipuler `data_F` en creux sans le convertir en tableau dense (61 188 variables) ;
  - deux grandes familles de modèles : régression et classification ;
  - si la solution est en one-hot, `predict` doit renvoyer du one-hot.

### 4. Baseline V1 – [notebooks/02_automl_baseline.ipynb](notebooks/02_automl_baseline.ipynb)

- **Détection automatique de la tâche** (`detect_task_baseline`) à partir de la forme et des valeurs de y.
- **Baseline Random Forest** (`train_baseline`) : sous-échantillonnage à 1 000 lignes, choix automatique de `RandomForestClassifier` ou `RandomForestRegressor`, calcul du score.
- **Scores de référence à battre :**

| Jeu      | Tâche                  | Métrique |  Score |
|----------|------------------------|----------|-------:|
| `data_D` | Classification binaire | Accuracy | 78,0 % |
| `data_C` | Multiclasse (10)       | Accuracy | 89,0 % |
| `data_B` | Régression             | R²       | 0,6605 |

### 5. Architecture de la pipeline

- [crafted_automl_architecture.md](crafted_automl_architecture.md) : description de la pipeline cible et du lien avec le cours.
- Schémas dans [media/](media/) : [pipeline_automl.png](media/pipeline_automl.png) et [automl_workflow_graph.png](media/automl_workflow_graph.png).

Étapes prévues :

1. Inspection et détection (type de tâche, types de variables, valeurs manquantes, déséquilibre)
2. Prétraitement et feature engineering (imputation, encodage, mise à l'échelle, sélection de variables)
3. Sélection de modèles sous budget temps
4. Optimisation des hyperparamètres (Optuna)
5. Combinaison de modèles (blending / stacking)

### 6. Étape 1 de la pipeline : inspection et détection

- [automl/data.py](automl/data.py) : chargement d'un dossier `<nom>.data` / `.type` / `.solution`.
  - Robuste aux pièges d'un jeu de test secret : `?` et `inf` lus comme manquants, texte codé en nombres (même code au test qu'au train), colonnes en moins ou en trop, indices creux commençant à 0 ou hors bornes, ligne vide, étiquettes texte dans `.solution`. Ce qui est appris au train est gardé dans `FeatureMeta` et réutilisé par `predict`.
  - Découpage train / valid / test **adaptatif** : la validation représente 20 % des petits jeux et 8 % des très grands, stratifiée en classification, en multi-label et en régression (par déciles).
- [automl/inspection.py](automl/inspection.py) :
  - `detect_task(y)` reconnaît la tâche : `binary`, `multiclass`, `multiclass_onehot`, `multilabel`, `regression`, `multioutput_regression`. L'objet `TaskInfo` convertit y vers le format scikit-learn (`encode_y`), puis les prédictions vers le format `.solution` (`decode_y`, qui reconstruit le one-hot et les étiquettes d'origine).
  - `inspect_data(X, types, y)` renvoie un `DataProfile` : colonnes numériques, catégorielles, binaires et constantes, taux de valeurs manquantes, cardinalité des catégorielles, variables asymétriques, densité, données de comptage creuses, répartition des classes et déséquilibre, asymétrie de la cible.
  - Le profil est calculé **sur le train uniquement**, pour éviter les fuites de données.

### 7. Étape 2 de la pipeline : prétraitement et feature engineering

[automl/preprocessing.py](automl/preprocessing.py) : `build_preprocessor(profile)` construit une pipeline scikit-learn adaptée au profil. Elle est ajustée sur le train, puis appliquée au valid et au test.

| Type de colonne                 | Traitement                                                                              |
|---------------------------------|-----------------------------------------------------------------------------------------|
| Numérique                       | imputation par la médiane (+ indicateur de manquant) puis `StandardScaler`              |
| Numérique asymétrique (≥ 0)     | imputation, `log1p`, puis `StandardScaler`                                              |
| Catégorielle                    | imputation par le mode, puis one-hot (20 modalités max, modalités rares regroupées)     |
| Binaire                         | imputation par le mode, puis `MinMaxScaler`                                             |
| Constante                       | supprimée                                                                               |
| Creux, données de comptage      | suppression des colonnes vides puis TF-IDF (la matrice reste creuse)                    |
| Creux, autres données           | suppression des colonnes vides puis `MaxAbsScaler`                                      |
| Dense très large (> 5 000 var.) | sélection des meilleures variables (`SelectKBest`)                                      |

Résultat sur les 6 jeux (partie train) :

| Jeu      | Tâche détectée           | Variables avant | Variables après | Remarques                                       |
|----------|--------------------------|----------------:|----------------:|-------------------------------------------------|
| `data_A` | multilabel (3)           |              24 |             173 | 6 colonnes avec manquants, labels déséquilibrés |
| `data_B` | regression               |              16 |              16 | 8 variables asymétriques passées en log         |
| `data_C` | multiclass_onehot (10)   |           1 568 |           1 568 | 4 colonnes binaires                             |
| `data_D` | binary                   |             144 |             143 | 1 colonne constante supprimée                   |
| `data_E` | binary                   |             259 |             259 | classes équilibrées                             |
| `data_F` | multiclass_onehot (20)   |          61 188 |          53 580 | creux, TF-IDF, 7 608 colonnes vides retirées    |

### 8. Vérification du prétraitement sur 20 jeux supplémentaires

- [scripts/generate_test_datasets.py](scripts/generate_test_datasets.py) crée `test_datasets/` (ignoré par git) au même format que le challenge :
  - **jeux réels proches des nôtres** : Adult, Titanic, California Housing, MNIST, 20 Newsgroups, Digits, Breast Cancer, Wine avec étiquettes 3/7/12, Diabetes ;
  - **jeux synthétiques** : classes déséquilibrées, multi-label avec catégorielles et NaN, régression à 3 sorties, 5 500 variables, creux avec valeurs négatives ;
  - **jeux pièges** `trap_*`, avec un sous-dossier `train/` et un sous-dossier `test/` sans solution : catégorie inconnue, NaN au test seulement, valeurs négatives dans une colonne passée en log, test d'une seule ligne, colonne entièrement vide, dernières colonnes creuses absentes du test.
- [scripts/check_preprocessing.py](scripts/check_preprocessing.py) vérifie les étapes 1 et 2 sur chaque jeu : **20/20 jeux OK** et **6/6** sur nos données.
- [notebooks/03_inspection_preprocessing.ipynb](notebooks/03_inspection_preprocessing.ipynb) : vérification détaillée, jeu par jeu, sur les 6 jeux d'origine.

### 9. Étape 3 de la pipeline : choix du modèle sous budget temps

- [automl/models.py](automl/models.py) : modèles candidats selon la tâche et le format, du moins coûteux au plus coûteux.

| Données | Tâche | Candidats |
| --- | --- | --- |
| Denses | classification | régression logistique → forêt aléatoire → HistGradientBoosting |
| Denses | régression | Ridge → forêt aléatoire → HistGradientBoosting |
| Creuses (texte) | classification | LinearSVC → régression logistique → Complement Naive Bayes |
| Creuses | régression | Ridge |

- [automl/metrics.py](automl/metrics.py) : score principal et métriques détaillées par tâche (voir plus haut).
- `fit` entraîne chaque candidat sur le train, le note sur la validation, garde le meilleur, mesure ses performances sur le test interne, puis le réentraîne sur train + valid.
- **Budget temps et reproductibilité.** Chaque candidat a une **formule de coût estimé** (`linear_cost`, `forest_cost`, `boosting_cost`), calibrée sur nos 6 jeux et qui ne dépend que de la taille des données. Le plan d'entraînement (quels modèles, sur combien de lignes) est fixé à l'avance : 50 % du budget pour les modèles, 75 % avec le réentraînement final. Un modèle trop coûteux est entraîné sur un sous-échantillon plutôt que sauté. Le chronomètre ne sert que de filet de sécurité.
  - Avant : `fit` dépassait le budget (112 s pour 60 s sur `data_A`) et pouvait choisir un modèle différent d'une exécution à l'autre.
  - Après : le budget est respecté sur les 6 jeux, et deux exécutions donnent exactement les mêmes choix et les mêmes prédictions (vérifié par `tests/test_model_selection.py`).

**Résultats actuels** (budget 60 s choisi pour les tests, et non imposé par le sujet ; 2 cœurs ; [benchmarks/step3_deterministic_budget.csv](benchmarks/step3_deterministic_budget.csv)) :

| Jeu | Tâche | Modèle retenu | Score valid | Test interne | Baseline (notebook 02) | `fit` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `data_A` | multi-label | forêt aléatoire | 0,881 | 0,877 | – | 16 s |
| `data_B` | régression | HistGradientBoosting | 0,799 | R² = 0,816 | R² = 0,661 | 8 s |
| `data_C` | multiclasse (10) | forêt aléatoire | 0,942 | 0,926 (acc. 92,7 %) | acc. 89,0 % | 35 s |
| `data_D` | binaire | forêt aléatoire | 0,804 | 0,793 (acc. 79,6 %) | acc. 78,0 % | 4 s |
| `data_E` | binaire | HistGradientBoosting | 0,819 | 0,860 | – | 10 s |
| `data_F` | multiclasse (20) | LinearSVC | 0,899 | 0,892 | – | 38 s |

### 10. Tests automatiques et organisation du code

- Dossier [tests/](tests/) : un fichier de test par module (voir le tableau plus haut), 30 tests. Les outils partagés sont dans `tests/conftest.py`.
- Noms de fichiers, de fonctions et de tests en anglais ; commentaires et messages en français pour l'équipe.
- [PROJECT_JOURNAL.md](PROJECT_JOURNAL.md) : journal des décisions techniques (qui a fait quoi, et pourquoi), pour le poster et la soutenance.
- [docs/STEPS_1_2_ROBUSTNESS.md](docs/STEPS_1_2_ROBUSTNESS.md) et [docs/STEP3_FIRST_MODELS.md](docs/STEP3_FIRST_MODELS.md) : explications détaillées des étapes 1 à 3 (les étapes 4 et 5 sont décrites dans la section 11 ci-dessous).

### 11. Étapes 4 et 5 : gains rapides, Optuna, validation croisée et ensembling

`fit` enchaîne maintenant quatre phases ([automl/\_\_init\_\_.py](automl/__init__.py), [automl/models.py](automl/models.py), [automl/selection.py](automl/selection.py)) :

| Phase | Ce qui se passe | Part du budget (coût estimé cumulé) |
| --- | --- | --- |
| 1. Candidats | chaque modèle avec ses réglages par défaut | 45 % |
| 2. Optuna | les 2 meilleurs modèles sont optimisés, au plus `AUTOML_N_TRIALS` essais au total | 65 % |
| 3. Ensembling | sélection gloutonne (Caruana et al., 2004) : on ajoute un à un, jusqu'à 10 fois, le modèle qui fait le plus monter la note de la moyenne des probabilités (ou des prédictions en régression) ; un modèle peut revenir plusieurs fois et pèse alors plus lourd, un modèle faible n'entre que s'il aide ; gardé seulement s'il bat le meilleur modèle seul | aucun entraînement en plus |
| 4. Modèle final | le gagnant est réentraîné sur train + valid, puis noté sur le test interne | 80 % |

- **Gains rapides** :
  - quand l'inspection détecte des classes déséquilibrées, Optuna essaie aussi `class_weight="balanced"`. C'est la validation qui décide : imposer ce réglage faisait perdre 7 points à la régression logistique sur `data_A` ;
  - quand la cible de régression est positive et asymétrique, elle est apprise en log (`TransformedTargetRegressor`).
- **Validation croisée en 5 plis** pour les petits jeux (≤ 5 000 lignes train + valid), si le budget permet d'y faire passer tous les candidats. Sinon, validation simple. Le même évaluateur sert aux phases 1 à 3, donc les scores sont comparables.
- **Reproductibilité conservée** : avant chaque essai Optuna, son coût estimé est comparé au budget restant. Ce n'est pas le chronomètre qui décide, donc deux exécutions font les mêmes essais (`TPESampler(seed=42)`).
- **Espaces de recherche** : `C` (logistique, LinearSVC), `alpha` (Ridge, Naive Bayes), nombre d'arbres, `max_features` et `min_samples_leaf` (forêt), `learning_rate`, `max_leaf_nodes`, `min_samples_leaf` et `l2_regularization` (HistGradientBoosting).

**Résultats** (2 cœurs, 20 essais Optuna ; [benchmarks/step4_optuna_ensemble_60s.csv](benchmarks/step4_optuna_ensemble_60s.csv) et [benchmarks/step4_optuna_ensemble_300s.csv](benchmarks/step4_optuna_ensemble_300s.csv)) :

| Jeu | Étape 3, 60 s (valid / test) | Étape 4-5, 60 s (valid / test) | Étape 4-5, 300 s (valid / test) | Modèle retenu à 300 s | `fit` à 300 s |
| --- | --- | --- | --- | --- | ---: |
| `data_A` | 0,881 / 0,877 | 0,883 / 0,880 | **0,888 / 0,885** | ensemble (boosting + forêt + logistique) | 41 s |
| `data_B` | 0,799 / 0,816 | 0,803 / 0,813 | 0,792 / **0,817** | boosting optimisé par Optuna (CV) | 99 s |
| `data_C` | 0,942 / 0,926 | 0,935 / 0,927 | **0,954 / 0,945** | forêt sur toutes les lignes | 114 s |
| `data_D` | 0,804 / 0,793 | 0,811 / 0,787 | 0,824 / 0,793 | forêt (CV) | 55 s |
| `data_E` | 0,819 / 0,860 | 0,834 / 0,863 | 0,838 / 0,863 | boosting optimisé par Optuna (CV) | 86 s |
| `data_F` | 0,899 / 0,892 | 0,902 / 0,905 | **0,906 / 0,907** | ensemble (Naive Bayes + logistique) | 62 s |

À lire avec prudence :

- les scores « valid » ne se comparent pas directement d'une colonne à l'autre : à 300 s, `data_B`, `data_D` et `data_E` passent en validation croisée, dont le score est plus fiable (et souvent un peu plus bas) qu'une validation simple ;
- le **test interne** est la meilleure mesure de la performance réelle : il progresse surtout sur `data_C` (+1,9 point) et `data_F` (+1,5 point) ;
- à 60 s, sur `data_D`, Optuna améliore la validation mais pas le test : avec ~450 lignes de validation, il apprend en partie le hasard du découpage. La validation croisée, active à 300 s, limite ce problème ;
- le budget est toujours respecté (114 s au maximum pour 300 s). Les estimations de coût sont volontairement prudentes : une partie du budget reste inutilisée. On pourra les ajuster après des mesures sur Skinner.

### Structure du dépôt

```text
automl/        package installé par pip : config, data, inspection, preprocessing, models, selection, search, metrics
tests/         tests pytest (un fichier par module)
scripts/       outils : installation, génération de jeux de test, vérifications, évaluation
notebooks/     01 exploration, 02 baseline, 03 à 05 visualisation des étapes 1 à 3
benchmarks/    scores enregistrés par scripts/evaluate_models.py (comparaison avant / après)
docs/          explications détaillées pour l'équipe
dataset/       données du challenge (local, ignoré par git)
test_datasets/ jeux de test générés (local, ignoré par git)
```

---

## Prochaines étapes

- [x] Transférer la détection de tâche et le chargement des données dans le package `automl/`
- [x] Ajouter le prétraitement (gestion des variables catégorielles de `data_A`, données creuses de `data_F`)
- [x] Vérifier le prétraitement sur des jeux supplémentaires et des cas pièges
- [x] Implémenter le modèle dans `fit`, puis `eval` et `predict` (avec sortie one-hot quand nécessaire)
- [x] Respecter le budget temps et rendre le choix du modèle reproductible
- [x] Battre les scores de la baseline (`data_B`, `data_C`, `data_D`)
- [x] Gains rapides : `class_weight="balanced"` essayé quand les classes sont déséquilibrées, transformation log de la cible asymétrique
- [x] Optimiser les hyperparamètres avec Optuna (`AUTOML_N_TRIALS`), avec validation croisée sur les petits jeux quand le budget le permet
- [x] Combiner les meilleurs modèles (ensembling)
- [ ] Demander aux enseignants les valeurs de `AUTOML_TIME_BUDGET`, `AUTOML_N_JOBS`, `AUTOML_N_TRIALS` du leaderboard
- [ ] Vérifier le budget temps et les scores sur Skinner
- [ ] Préparer le poster et la soutenance
