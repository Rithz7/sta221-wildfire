# Serving the random forest as an API

A FastAPI service that returns the probability that a newly reported California fire reaches 300 acres, using the bootstrap random forest from `src/model/train_random_forest.py`. Training is tracked in MLflow and the service ships as a Docker image.

| File | What it does |
|---|---|
| `train_mlflow.py` | Refits the forest (400 trees, `min_samples_leaf=25`, `max_features="sqrt"`, the setting chosen in `results/forest_pca/forest_validation.csv`) on 1992–2010, Platt-calibrates on 2011–2015, scores both test periods, logs params/metrics/model to MLflow, registers `wildfire-forest`, and writes `serving/model/forest.joblib` |
| `app.py` | FastAPI app: `GET /health`, `GET /model`, `POST /predict` (1–1000 fires per call) |
| `Dockerfile` | `python:3.11-slim` image with the model baked in, non-root user, healthcheck, 2 uvicorn workers |
| `bench_latency.py` | Latency on real 2021–2024 fires, in process or over HTTP, plus an API vs offline parity check |
| `tests/test_app.py` | API contract tests |

## Run it

After the data pipeline in the main README (`weather.parquet` must exist):

```sh
pip install -r serving/requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD/serving"
python serving/train_mlflow.py                  # ~15 s fit on 4 cores
mlflow ui --backend-store-uri sqlite:///mlflow.db

PYTHONPATH=. pytest -q serving/tests
docker build -f serving/Dockerfile -t wildfire-api:1.0 .
docker run --rm -p 8000:8000 wildfire-api:1.0    # docs at http://localhost:8000/docs
python serving/bench_latency.py --url http://127.0.0.1:8000 --label docker
```

`POST /predict` takes the model's 41 columns: 9 location, season and local-history features, 30 gridMET summaries of the 7 days before discovery, the `wx_imputed` flag, and the `agency` and `owner` categories. Numeric fields may be null; the pipeline's median imputer fills them. Each prediction returns the calibrated probability, the raw forest score, and `top10_flag`, which is true when the probability is at or above the riskiest-10% cut-off of the 2011–2015 calibration fires (0.0241), so no test-period data sets the threshold.

## Retrained model

Same split as the repo: train 1992–2010, calibrate 2011–2015. Top 10% = the riskiest tenth of fires in that period.

| Test period | Fires | Large fires | Found in top 10% | Recall | AP | ROC AUC |
|---|---|---|---|---|---|---|
| 2016–2020 | 43,892 | 520 | 247 | 47.5% | 0.0621 | 0.790 |
| 2021–2024 | 30,680 | 282 | 152 | 53.9% | 0.0675 | 0.828 |

The committed `results/forest_pca/forest_metrics.csv` has 246 and 154 found, AP 0.0622 and 0.0681. The fire counts match exactly, so the small gap is in the features or fit, most likely a revision in the gridMET files downloaded on 2026-12-20; it was not traced further.

## Latency

Measured 2026-12-20 on a 4-vCPU Intel Xeon @ 2.10 GHz cloud VM, one sequential client, 1,000 single-fire requests and 50 calls per batch size, using real 2021–2024 fires. Raw numbers are in `results/`.

| | Single fire p50 / p95 / p99 | 100 fires p50 | 1,000 fires p50 | Throughput at 1,000 |
|---|---|---|---|---|
| Model in process | 18.8 / 23.4 / 29.8 ms | 25.1 ms | 55.1 ms | ~18,200 fires/s |
| Docker, over HTTP | 24.5 / 32.0 / 39.5 ms | 36.7 ms | 106.1 ms | ~9,400 fires/s |

The API returned exactly the offline probabilities for all 1,000 single requests (max absolute difference 0.0). The container used 333 MiB of memory with both workers loaded; the image is 753 MB and the model file 6.8 MB. Most of the single-fire time is the forest walking 400 trees on one row, which is why batching helps so much.
