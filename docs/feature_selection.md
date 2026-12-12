# Feature Selection integration

Implement in `problems/feature_selection.py` and register `feature-selection`. A chromosome is a binary list with the same length as the number of features and at least one active bit. Configure sample count, total and informative feature counts, dataset seed, holdout and cross-validation settings, model parameters and alpha in [0, 1].

Generate a seeded classification dataset with informative and irrelevant features, for example with scikit-learn. Fix a stratified holdout split and a separate set of seeded cross-validation splits inside the training partition. All modes must reconstruct the same data and splits. Run preprocessing and logistic regression inside a scikit-learn pipeline to fit transformations separately in each training fold. Make hidden nested parallelism explicit by using one evaluation job and controlling numerical library threads on each host.

Use the paper's objective, `alpha * cv_accuracy + (1 - alpha) * (1 - selected_features / total_features)`, with a default alpha of 0.9 as a starting point. Use random initialization, one-point crossover and per-bit flips. Repair an empty mask by setting one randomly chosen bit with the supplied RNG, including when crossover produces an empty mask. Handle the one-feature case when choosing a split point. [Reference paper](https://arxiv.org/html/2005.05268v1)

Test mask length, valid operators, repair, known objective calculations, deterministic dataset reconstruction and fixed split membership. Compare repeated runs in all three execution modes with the shared benchmark. For final reporting, fit the training data with the selected features and measure accuracy on the untouched holdout. Also measure the all-feature baseline on that holdout. Report CV accuracy, holdout accuracy, fitness, count and percentage of eliminated features, runtime, evaluation count and convergence. Plot selected features, holdout accuracy and feature counts. If informative feature indices are known, report their recovery. Add scikit-learn as a pinned dependency when implementing this module. [Problem integration guide](adding_a_problem.md)

## Implementation

`problems/feature_selection.py` builds the data with `make_classification` (two classes, one cluster per class, no redundant or repeated columns). The informative columns are generated first and then moved by a permutation seeded with `dataset_seed`, so their indices are known for the recovery report. A stratified holdout split and a `StratifiedKFold` set are both seeded with `dataset_seed`, and every array is read-only. Workers rebuild identical data from the JSON config.

| Option | Default | Meaning |
| --- | --- | --- |
| `sample_count` | required | Rows before the holdout split |
| `feature_count` | required | Mask length |
| `informative_count` | required | Columns that carry the class signal |
| `dataset_seed` | required | Data, column permutation, holdout and CV splits |
| `holdout_fraction` | 0.25 | Untouched final test share |
| `cv_folds` | 5 | Stratified folds inside the training partition |
| `alpha` | 0.9 | Fitness weight of CV accuracy |
| `regularization` | 1.0 | L2 strength of logistic regression (scikit-learn `alpha`, which is `1 / C`) |

The model is `StandardScaler` followed by `LogisticRegression(solver="lbfgs", max_iter=1000)` in one pipeline, and `cross_val_score` runs with `n_jobs=1`. Fitness is `alpha * cv_accuracy + (1 - alpha) * (1 - selected / total)`. The mutation probability is the independent flip probability of each bit. Initialization draws each bit with probability 0.5. Every operator returns a new list and repairs an empty mask by setting one bit chosen with the supplied RNG. A one-feature problem has no interior split point, so crossover copies the first parent.

Start each worker with numerical library threads limited to one, for example `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` on Linux or `$env:OMP_NUM_THREADS=1` (and the other two) in PowerShell before `uvicorn`. Use the same setting for the master.

## Run

```console
python main.py run --problem feature-selection --algorithm standard --config configs/feature-selection/smoke.json
python main.py benchmark --problem feature-selection --config configs/feature-selection/benchmark.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002 --timeout 120 --algorithms standard sequential-fast-slow distributed-fast-slow sequential-island distributed-island
python -m problems.feature_selection_report results/feature-selection/<experiment-id>
```

`configs/feature-selection/benchmark.json` uses 600 samples, five seeds and two cases: 30 features with 6 informative and 60 features with 8 informative. Its mutation rates (Standard 0.05, fast 0.15, slow 0.02 per bit) are presets, not tuned values.

The benchmark never touches the holdout. `problems.feature_selection_report` reads `best_solutions.json` and the case configs of a finished experiment, refits every saved best mask on the whole training partition and scores it once on the holdout. It also scores the all-feature model as a baseline. It writes `feature_selection.csv` (one row per run with fitness, CV and holdout accuracy, selected and eliminated feature counts, eliminated percentage, informative recall and selected noise columns), `feature_selection_summary.csv` (mean, sample standard deviation and median per case and variant), `feature_selection.json` (baselines, informative indices, scikit-learn version) and a `feature_selection.png` per case. The benchmark's own `environment.json` does not list scikit-learn, so take its version from `feature_selection.json`.
