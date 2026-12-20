# AutoML – Machine Learning Challenge

Projet AAG (Méthodologie IA et méthodes classiques) – M1 Informatique parcours IA, Le Mans Université.

**Équipe :** NKEOUA MBEMBA Lionel Sachat · MOULAI Amine · FARACH Zakaria
**Enseignants référents :** Aghilas Sini · Théo Mariotte · Nicolas Dugué

---

## Le projet en 30 secondes

Une bibliothèque AutoML écrite **uniquement avec scikit-learn** (et Optuna). On lui donne un dossier de données, sans rien lui dire, et elle :

1. **détecte seule le type de problème** (binaire, multiclasse, one-hot, multi-label, régression) ;
2. **prépare les données** (valeurs manquantes, catégories, échelles, données creuses) ;
3. **essaie plusieurs modèles** (régression logistique / Ridge, forêt aléatoire, gradient boosting…) ;
4. **optimise leurs hyperparamètres** avec Optuna ;
5. **combine les meilleurs** en un ensemble, s'il fait mieux qu'un modèle seul ;
6. **prédit** au format exact du fichier `.solution`.

Le tout **sans dépasser le budget temps** imposé, et de façon **reproductible** : deux exécutions donnent les mêmes prédictions.

```python
import automl

automl.fit("dataset/data_E")               # entraîne, compare, optimise
automl.eval()                              # affiche les métriques
preds = automl.predict("dossier_de_test")  # même forme que le fichier .solution
```

---

## 1. Installation (à faire avant la présentation)

Toutes les commandes se lancent depuis la racine du projet, le dossier qui contient `pyproject.toml`.

### Windows

```powershell
cd C:\Users\LIONEL\Desktop\AutoML\AutoML
python -m venv automl_env
.\automl_env\Scripts\python.exe -m pip install . pytest
```

Activer l'environnement, **dans chaque nouveau terminal** :

| Terminal | Commande |
| --- | --- |
| PowerShell | `.\automl_env\Scripts\Activate.ps1` |
| Invite de commandes (cmd) | `automl_env\Scripts\activate.bat` |

L'invite doit commencer par `(automl_env)`.

- Si PowerShell refuse l'activation : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (une seule fois).
- Si `No module named 'scipy'` s'affiche : l'environnement n'est pas activé dans ce terminal.
- Après un `git pull` ou une modification de `automl/` : relancer `pip install .`

### Linux / Skinner

```bash
cd ~/AutoML
bash scripts/setup_autoML.bash
source ./automl_env/bin/activate
pip install . pytest
```

### Les données

Copier les 6 jeux (`data_A` … `data_F`) dans un dossier `dataset/` à la racine du projet. Sur Skinner, on peut aussi les lire directement avec `--folder /info/corpus/ChallengeMachineLearning`.

`dataset/` est ignoré par git : `data_C.data` fait 65 Mo, alors que le sujet interdit les fichiers de plus de 5 Mo dans le dépôt.

---

## 2. Démonstration

Quatre commandes

| # | Question du jury | Commande | Résultat attendu | Durée |
| --- | --- | --- | --- | --- |
| 1 | « Est-ce que le code fonctionne ? » | `python -m pytest tests` | `34 passed` | ~2 min |
| 2 | « Les données sont-elles bien préparées ? » | `python scripts/check_preprocessing.py --folder dataset` | `6/6 jeux OK` | ~1 min |
| 3 | « Quel modèle est choisi, et avec quel score ? » | `python scripts/evaluate_models.py data_E --budget 60` | tableau des modèles, modèle retenu, score de test | ~30 s |
| 4 | « Et avec l'interface du sujet ? » | `python -c "import automl; automl.fit('dataset/data_E'); automl.eval()"` | métriques `valid_*` et `test_*` | jusqu'à 10 min |

Conseil : lancez la commande 1 en début de présentation, elle tourne pendant que vous expliquez le projet.

La commande 4 utilise le budget par défaut (600 s). Pour la démonstration, fixez d'abord un budget plus court, valable pour tout le terminal :

| Terminal | Commande |
| --- | --- |
| PowerShell | `$env:AUTOML_TIME_BUDGET = "60"` |
| cmd | `set AUTOML_TIME_BUDGET=60` |
| Linux / Skinner | `export AUTOML_TIME_BUDGET=60` |

### Ce qu'affiche la commande 3

```text
=== data_E === (budget 60 s, 2 cœurs)
  Tâche : binary   (validation simple)
  modèle                                                                   score valid   durée  lignes
  logistic_regression                                                           0.5562    0.1s    2355
  random_forest                                                                 0.7388    5.0s    2355
  hist_gradient_boosting                                                        0.8194    3.4s    2355
  hist_gradient_boosting (optuna #0)                                            0.8150    6.1s    2355
  hist_gradient_boosting (optuna #1)                                            0.8344    8.8s    2355
  ensemble(hist_gradient_boosting (optuna #1) x3 + hist_gradient_boosting)      0.8428    0.0s    2355  <- retenu
  Test interne du modèle retenu : score 0.8503  (accuracy=0.8503 ; bal_acc=0.8502 ; precision=0.8511 ; rappel=0.8502 ; f1=0.8502)
  fit total : 25.4 s
```

Comment l'expliquer, ligne par ligne :

| Lignes | Ce qu'il faut dire |
| --- | --- |
| `logistic_regression`, `random_forest`, `hist_gradient_boosting` | **Phase 1** : chaque modèle avec ses réglages par défaut. Le modèle linéaire est presque au hasard (0,56) : le problème n'est pas linéaire. |
| `… (optuna #N)` | **Phase 2** : Optuna essaie d'autres hyperparamètres du boosting. L'essai n° 1 passe de 0,819 à 0,834. |
| `ensemble(…)` | **Phase 3** : moyenne de plusieurs modèles. `x3` = ce modèle compte 3 fois dans la moyenne. Durée 0 : il est noté sans réentraîner. |
| `<- retenu` | Le meilleur score de validation, réentraîné ensuite sur train + valid. |
| `Test interne` | Score sur des données **jamais utilisées pour choisir** : c'est l'estimation honnête de la performance. |
| `fit total` | 25,4 s pour 60 s de budget : **budget respecté**. |

### Commandes complémentaires

```powershell
python scripts/evaluate_models.py --budget 120 --csv                     # les 6 jeux + CSV dans benchmarks/ (~8 min)
python scripts/check_preprocessing.py                                    # 20 jeux de test et pièges -> 20/20 jeux OK
python scripts/evaluate_models.py data_C --budget 60 --n-jobs 4          # avec 4 cœurs
python -m pytest tests -v                                                # le détail, test par test
```

`check_preprocessing.py` sans option utilise `test_datasets/`, à créer une fois avec `python scripts/generate_test_datasets.py` (accès Internet nécessaire, à ne pas lancer sur Skinner).

Prédire sur un dossier de test **sans** `.solution`, comme le fera l'évaluateur :

```powershell
python -c "import automl; automl.fit('test_datasets/trap_nan_in_test/train'); print(automl.predict('test_datasets/trap_nan_in_test/test').shape)"
```

Résultat attendu : `(500,)`.

---

## 3. Comment ça marche

![Pipeline AutoML](media/pipeline_automl.png)

Les pourcentages sont la part du budget temps (en coût **estimé**) autorisée à la fin de chaque phase. Le reste couvre le chargement, le prétraitement et une marge.

### Les trois idées clés

**1. Pas de fuite de données.** Les données sont coupées en trois :

| Partie | Rôle |
| --- | --- |
| Train | apprendre (modèles, prétraitement, profil des colonnes) |
| Valid | **choisir** (modèle, hyperparamètres, ensemble) |
| Test interne | **mesurer** la généralisation, une seule fois, à la fin |

Sur les petits jeux (≤ 5 000 lignes), la validation simple est remplacée par une **validation croisée en 5 plis**, plus fiable, si le budget le permet.

**2. Budget temps respecté et résultats reproductibles.** Chaque modèle a une **formule de coût estimé**, calibrée sur nos jeux et qui ne dépend que de la taille des données. Le plan (quels modèles, sur combien de lignes, combien d'essais Optuna) est fixé à partir de ces estimations, pas du chronomètre. Deux exécutions font donc exactement les mêmes choix, et le chronomètre ne sert que de filet de sécurité.

**3. Les décisions sont prises par la validation.** Exemples : Optuna peut essayer `class_weight="balanced"` quand les classes sont déséquilibrées, mais ne l'impose pas ; un ensemble n'est gardé que s'il bat le meilleur modèle seul.

### Les modèles et leurs hyperparamètres

| Modèle | Utilisé pour | Hyperparamètres optimisés par Optuna |
| --- | --- | --- |
| Régression logistique | classification | `C` (régularisation), `class_weight` si classes déséquilibrées |
| LinearSVC | classification, données creuses | `C`, `class_weight` |
| Complement Naive Bayes | texte (comptages de mots) | `alpha` (lissage) |
| Ridge | régression | `alpha` (régularisation) |
| Forêt aléatoire | classification et régression | `n_estimators`, `max_features`, `min_samples_leaf` |
| HistGradientBoosting | classification et régression | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` |

### Variables imposées par le sujet

| Variable | Rôle | Défaut si absente |
| --- | --- | --- |
| `AUTOML_TIME_BUDGET` | durée maximale d'un `fit` (secondes) | 600 |
| `AUTOML_N_JOBS` | nombre de cœurs (`-1` est ramené à 1) | 1 |
| `AUTOML_N_TRIALS` | nombre maximal d'essais Optuna | 20 |

Le sujet ne fixe **aucune valeur** : les budgets de 60 s et 120 s utilisés ici sont des choix de test. Avec `scripts/evaluate_models.py`, on les règle avec `--budget` et `--n-jobs`.

---

## 4. Démarche méthodologique et lien avec le cours

Le projet est réalisé dans le cadre des modules *Méthodologie pour l'Intelligence Artificielle* et *Méthodes Classiques d'IA*. Chaque étape de la pipeline applique une notion vue en cours :

### Inspection et analyse exploratoire (EDA)

- **Tâche et cible** : détection automatique de la nature du problème. Au-delà de « binaire, multiclasse ou régression », la pipeline reconnaît aussi le multiclasse one-hot, le multi-label et la régression à plusieurs sorties (`inspection.py`).
- **Typologie des variables** : colonnes numériques, catégorielles, binaires, constantes, et taux de valeurs manquantes.
- **Contrôle de qualité** : variables asymétriques et déséquilibre des classes (*class imbalance*). L'exploration détaillée des 6 jeux est dans le notebook 01.

### Prétraitement et ingénierie des données

> *« 80 % de la réussite d'un projet ML repose sur la qualité et la préparation des données. »*

- **Nettoyage et imputation** : médiane pour les numériques, valeur la plus fréquente pour les catégorielles, avec un indicateur « valeur manquante ». Tout est ajusté **sur le train seulement**, pour éviter la fuite de données (*data leakage*).
- **Encodage et mise à l'échelle** : one-hot encoding des catégorielles, `StandardScaler` pour les numériques, `MaxAbsScaler` pour les données creuses (il préserve les zéros).
- **Feature engineering** : transformation `log1p` des variables asymétriques, pondération TF-IDF des comptages de mots.
- **Sélection de variables** : méthodes *Filter* (suppression des colonnes constantes, `SelectKBest` au-delà de 5 000 colonnes).

### Sélection de modèles et optimisation des hyperparamètres (HPO)

- **Algorithmes classiques** : régression logistique et Ridge, SVM linéaire, Naive Bayes, forêt aléatoire, gradient boosting. Tous viennent de scikit-learn, comme l'impose le sujet.
- **Recherche d'hyperparamètres** : optimisation bayésienne avec Optuna (algorithme TPE), plus efficace qu'une *GridSearch* ou une *RandomSearch* quand le nombre d'essais est limité. Les réglages explorés (`C`, `alpha`, `min_samples_leaf`, `l2_regularization`…) contrôlent la régularisation, c'est-à-dire le **compromis biais-variance**.

### Combinaison de modèles (ensembling)

- **Sélection d'ensemble gloutonne** (Caruana, 2004), une forme de *blending* : à chaque tour, on ajoute le modèle qui fait le plus monter le score de validation, puis on moyenne les probabilités. L'ensemble n'est gardé que s'il bat le meilleur modèle seul.

### Évaluation et validation statistique

- **Protocole** : découpage train / valid / test **stratifié**, et **validation croisée stratifiée en 5 plis** (*Stratified K-Fold*) sur les petits jeux, pour une évaluation robuste sans surapprentissage. Le test interne n'est jamais utilisé pour choisir.
- **Métriques adaptées** :
  - *classification* : accuracy, accuracy équilibrée, précision, rappel et F1 macro ;
  - *régression* : R², MSE, RMSE, MAE, RSE.

### Ce qui n'a pas été retenu (pistes d'amélioration)

| Notion du cours | Statut | Raison ou piste |
| --- | --- | --- |
| `RobustScaler` | non utilisé | l'imputation par la médiane et le `log1p` traitent déjà les valeurs extrêmes |
| Sélection *Wrapper* / *Embedded* (Lasso), réduction de dimension (PCA) | non utilisées | coûteuses dans le budget temps ; piste pour les jeux très larges |
| *Stacking* (un modèle qui apprend à combiner les autres) | non utilisé | la sélection gloutonne est plus simple et moins exposée au surapprentissage ; piste d'amélioration |
| ROC-AUC | non calculée | piste : l'ajouter aux métriques de classification |

---

## 5. Les données

| Jeu | Lignes | Variables | Tâche |
| --- | ---: | ---: | --- |
| `data_A` | 34 190 | 24 (11 numériques, 13 catégorielles, valeurs manquantes) | multi-label (3 labels) |
| `data_B` | 5 000 | 16 | régression |
| `data_C` | 15 000 | 1 568 | multiclasse one-hot (10 classes) |
| `data_D` | 2 984 | 144 | binaire |
| `data_E` | 3 140 | 259 | binaire |
| `data_F` | 13 142 | 61 188 (format creux) | multiclasse one-hot (20 classes) |

---

## 6. Résultats

Budget de 120 s par jeu, 2 cœurs. **Score du test interne**, c'est-à-dire sur des données jamais utilisées pour choisir le modèle :

| Jeu | Tâche | Baseline (notebook 02) | Notre AutoML | Modèle retenu |
| --- | --- | --- | --- | --- |
| `data_A` | multi-label | – | 0,881 | ensemble forêt + régression logistique |
| `data_B` | régression | R² 0,661 | **R² 0,813** | ensemble boosting + forêt |
| `data_C` | multiclasse (10) | accuracy 89,0 % | **accuracy 94,6 %** | ensemble forêt + régression logistique |
| `data_D` | binaire | accuracy 78,0 % | **accuracy 79,6 %** | ensemble forêt + boosting |
| `data_E` | binaire | – | 0,854 | ensemble boosting optimisé + régression logistique |
| `data_F` | multiclasse (20) | – | 0,916 | ensemble Naive Bayes optimisé + régression logistique |

- **Le score** vaut la moyenne de l'accuracy et du F1 macro en classification, et le R² en régression. Plus il est grand, mieux c'est.
- **Reproductibilité vérifiée** : deux évaluations complètes lancées à des heures différentes ont donné exactement les mêmes modèles et les mêmes scores.
- La baseline n'existait que pour `data_B`, `data_C` et `data_D` ; notre AutoML la dépasse sur les trois.

---

## 7. Lire le fichier CSV des résultats

`python scripts/evaluate_models.py --csv` écrit **un seul fichier** dans `benchmarks/`, nommé `results_<budget>s_<date>_<heure>.csv`, avec **une ligne par modèle essayé** :

| Colonne | Contenu |
| --- | --- |
| `dataset`, `task` | le jeu et la tâche détectée |
| `model` | le modèle essayé (réglages par défaut, `optuna #N` ou `ensemble(...)`) |
| `selected` | `True` pour le modèle retenu, une seule fois par jeu |
| `valid_score` | le score qui a servi à choisir (validation) |
| `test_score` | le score honnête sur le test interne, rempli **seulement** pour le modèle retenu |
| `accuracy`, `precision`, `rappel`, `f1` | métriques de classification, sur la validation (vides en régression) |
| `rmse`, `rse`, `mae` | métriques de régression, sur la validation (vides en classification) |
| `duration_s`, `rows` | durée et nombre de lignes de l'entraînement |

N'afficher que les modèles retenus du dernier fichier (PowerShell) :

```powershell
Import-Csv (Get-ChildItem benchmarks\results_*.csv | Sort-Object LastWriteTime | Select-Object -Last 1) | Where-Object selected -eq "True" | Format-Table dataset, model, valid_score, test_score
```

Lexique rapide des métriques :

| Métrique | Signification | Meilleur |
| --- | --- | --- |
| `accuracy` | part des prédictions correctes (par label en multi-label) | grand |
| `precision` | parmi les prédictions d'une classe, la part de vraies (moyenne sur les classes) | grand |
| `rappel` | parmi les vrais éléments d'une classe, la part retrouvée (moyenne sur les classes) | grand |
| `f1` | équilibre entre précision et rappel | grand |
| `rmse` / `mae` | erreur moyenne, dans l'unité de la cible | petit |
| `rse` | erreur relative = 1 − R² (0 = parfait, 1 = pas mieux que la moyenne) | petit |

---

## 8. Respect du sujet

| Exigence | Comment | Vérifié par |
| --- | --- | --- |
| Interface `fit` / `eval` / `predict`, classe `AutoML()` | `automl/__init__.py` | `tests/test_automl_contract.py` |
| `predict` : même forme que `.solution`, one-hot restitué | `TaskInfo.decode_y` | `tests/test_automl_contract.py` |
| Budget temps, cœurs, nombre d'essais | lus à chaque `fit`, plan par coûts estimés | `tests/test_model_selection.py`, `tests/test_config.py` |
| Reproductibilité | graine 42 partout, décisions sur estimations | `tests/test_model_selection.py` |
| Uniquement scikit-learn (+ Optuna), aucun accès réseau | aucun import interdit dans `automl/` | `tests/test_compliance.py` |
| Aucun fichier > 5 Mo ni modèle sauvegardé | données et venv ignorés par git | `tests/test_compliance.py` |
| Installation par `pip install .` | `pyproject.toml` n'installe que `automl/` | installation dans un venv vierge |

---

## 9. Organisation du dépôt

```text
automl/            le package installé par pip
  __init__.py        interface fit / eval / predict
  config.py          variables AUTOML_*, graine, chronomètre
  data.py            chargement et découpage
  inspection.py      détection de la tâche, profil des données
  preprocessing.py   prétraitement
  models.py          candidats, espaces Optuna, coûts estimés
  search.py          phases 1 à 4 (candidats, Optuna, ensemble, modèle final)
  selection.py       évaluation (validation simple ou croisée) et ensemble
  metrics.py         score principal et métriques
tests/             34 tests pytest, un fichier par module
scripts/           installation, vérifications, évaluation
notebooks/         01 exploration, 02 baseline, 03 à 05 visualisation des étapes
benchmarks/        CSV produits par scripts/evaluate_models.py
docs/              préparation de la soutenance et explications détaillées
media/             schéma de la pipeline (pipeline_automl.png)
dataset/           données du challenge (local, ignoré par git)
```

---

## 10. Livrables du projet

1. **Code source AutoML** : la pipeline fonctionnelle et automatisée de ce dépôt.
2. **Poster Crafted AutoML** : synthèse visuelle de la démarche méthodologique et des résultats. Le schéma [media/pipeline_automl.png](media/pipeline_automl.png) peut y être repris.
3. **Soutenance orale** : présentation individuelle de 10 minutes. Le support de préparation est [docs/DEFENSE_PREPARATION.pdf](docs/DEFENSE_PREPARATION.pdf).

