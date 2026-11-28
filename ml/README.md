# Offline six-plan structural stability workflow

These commands use the embedded FastAPI simulator kernel. Generated data and models stay under `ml/`,
outside the static frontend bundle; the local best-structure API reads the trained model artifacts.

```bash
python3 -m pip install -r requirements.txt
python3 ml/audit_csv.py /absolute/path/to/talay_cantile_structural_dataset-v3.csv
python3 ml/label_dataset.py /absolute/path/to/talay_cantile_structural_dataset-v3.csv --smoke
python3 ml/label_dataset.py /absolute/path/to/talay_cantile_structural_dataset-v3.csv
python3 ml/train_models.py ml/data/labeled_runs.jsonl --catboost-iterations 100 200 300 500
python3 ml/compare.py --location Talay --soil clay --length 9.5 --width 9.5 --stories 3
python3 ml/plot_results.py
```

Grouped validation selects the model by best-shape accuracy first and MAE as the tie-breaker.
The selected model and the training-set-mean baseline are then evaluated on the untouched grouped
test split. The website and comparison command both use that selected model by default.
CatBoost iteration counts are compared as boosting rounds; Random Forest has no epochs and uses
200 trees.

The target is `residual_drift_pct`: the simulator's settled post-load horizontal drift in percentage units.
Lower is better. Vertical loading is independent and its horizontal residual drift is zero. The system
does not claim a post-vertical residual-stability score, and it does not accumulate damage between cases.
The comparison uses fixed location, soil, bounding-box length and width, story count, and story height.
Nominal target area is calculated as `Length × Width`. Story height defaults to 3.0 m and the local
simulator accepts 2.5–5.5 m; 5.5 m is a practical UI/model envelope, not a universal code maximum.
Training labels are generated from eligible CSV base configurations every 0.5 m from 2.5 through
5.5 m per story, with equal-area normalization and the simulator's default independent load inputs.

The website's best-structure panel and story-impact predictions use these offline CSV-derived simulator
labels. It no longer asks users to generate browser-side synthetic training scenarios.
