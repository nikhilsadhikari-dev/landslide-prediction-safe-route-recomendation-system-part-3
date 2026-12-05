# Landslide Safe Route

Predicts landslide risk for any location and recommends the safest road between two places.
Every alternative road route is sampled every 500 m, scored with a calibrated machine-learning
model, and ranked by safety, speed, or a balance of both.

## Layout

```
landslide/          core package: features, models, calibration, predictor, data providers,
                    route planning, FastAPI service (api.py) and the web map (static/)
scripts/            train.py, benchmark.py, experiments.py, ablation_ladder.py,
                    validate_live_features.py
tests/              automated tests
```

Not included in this repository: the training dataset, the trained model, and generated
reports.

## Setup

```bash
pip install -r requirements.txt
```

Point the code at your data and model folders (defaults shown):

| Variable              | Default                                  |
|-----------------------|------------------------------------------|
| `LANDSLIDE_DATA`      | `data/final_dataset_with_features.csv`   |
| `LANDSLIDE_ARTIFACTS` | `artifacts/`                             |
| `LANDSLIDE_REPORTS`   | `reports/`                               |

## Train

```bash
python scripts/train.py --trials 30
```

This writes the model bundle to `artifacts/` and the metrics and figures to `reports/`.

## Run

```bash
uvicorn landslide.api:app --port 8000
```

Open http://localhost:8000 for the map, or http://localhost:8000/docs for the API.

With Docker:

```bash
docker build -t landslide-safe-route .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" landslide-safe-route
```

## Test

```bash
python -m pytest -q
```

Tests that need the dataset or a trained model are skipped when those are missing.
