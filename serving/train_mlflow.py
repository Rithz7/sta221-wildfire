"""Retrain the bootstrap random forest with MLflow tracking and export it for serving.

Mirrors `model.train_random_forest` + `model.weather_model_training` for the
setting that won the repo's rolling validation (min_samples_leaf=25,
max_features="sqrt"; see results/forest_pca/forest_validation.csv):
fit on 1992-2010, Platt-calibrate on 2011-2015, evaluate on 2016-2020 and
2021-2024. Logs params, metrics, the fitted pipeline and the serving bundle.

    PYTHONPATH=src:serving python serving/train_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from data_pipeline.cohort import PROCESSED, ROOT
from features import FEATURES, NUMERIC
from model.preprocessing import build_preprocessor

SERVE_DIR = ROOT / "serving/model"
PARAMS = dict(n_estimators=400, min_samples_leaf=25, max_features="sqrt",
              max_samples=.25, random_state=221)


def top_share_threshold(scores, share=.10):
    """Score at which the riskiest `share` of fires begins."""
    k = int(np.ceil(len(scores) * share))
    return float(np.sort(scores)[::-1][k - 1])


def evaluate(y, p):
    top = np.argsort(-p, kind="stable")[:int(np.ceil(len(p) * .1))]
    return dict(fires=len(y), large_fires=int(y.sum()), ap=average_precision_score(y, p),
                roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, p),
                brier=brier_score_loss(y, p), large_found_top10=int(y[top].sum()),
                recall_top10=y[top].sum() / y.sum(), precision_top10=y[top].mean())


def main(n_jobs):
    df = pd.read_parquet(PROCESSED / "weather.parquet")
    x, y = df[FEATURES], df.y.to_numpy()
    train, cal = (df.split == "train").to_numpy(), (df.split == "recal").to_numpy()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("wildfire-will-it-grow")
    with mlflow.start_run(run_name="random_forest_platt") as run:
        mlflow.log_params({**PARAMS, "train_years": "1992-2010", "calibration_years": "2011-2015",
                           "n_features": len(FEATURES), "train_rows": int(train.sum()),
                           "large_fire_acres": 300})
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            pipe = make_pipeline(build_preprocessor(NUMERIC),
                                 RandomForestClassifier(**PARAMS, n_jobs=n_jobs)).fit(x[train], y[train])
        mlflow.log_metric("fit_seconds", time.perf_counter() - start)

        raw = pipe.predict_proba(x)[:, 1]
        logits = logit(raw.clip(1e-12, 1 - 1e-12)).reshape(-1, 1)
        calibrator = LogisticRegression(penalty=None).fit(logits[cal], y[cal])
        platt = calibrator.predict_proba(logits)[:, 1]

        report = {}
        for split, label in [("test", "2016_2020"), ("test2", "2021_2024")]:
            m = (df.split == split).to_numpy()
            report[label] = evaluate(y[m], platt[m])
            mlflow.log_metrics({f"{label}_{k}": float(v) for k, v in report[label].items()})
        print(json.dumps(report, indent=1))

        # Flag threshold comes from the calibration years only, never the test years.
        threshold = top_share_threshold(platt[cal])
        mlflow.log_metric("top10_threshold_calibrated", threshold)

        bundle = dict(model=pipe, calibrator=calibrator, features=FEATURES,
                      top10_threshold=threshold, params=PARAMS,
                      mlflow_run_id=run.info.run_id, test_metrics=report)
        SERVE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, SERVE_DIR / "forest.joblib", compress=3)
        mlflow.log_metric("bundle_mb", (SERVE_DIR / "forest.joblib").stat().st_size / 2**20)
        mlflow.log_artifact(str(SERVE_DIR / "forest.joblib"), "serving_bundle")
        mlflow.log_artifact(str(ROOT / "results/forest_pca/forest_validation.csv"), "tuning")

        sample = x[cal].head(5)
        mlflow.sklearn.log_model(pipe, name="random_forest",
                                 signature=infer_signature(sample, pipe.predict_proba(sample)[:, 1]),
                                 input_example=sample, registered_model_name="wildfire-forest",
                                 # Types of a model trained in this run, not loaded from elsewhere.
                                 skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree",
                                                      "sklearn.compose._column_transformer._RemainderColsList"])
        print("run", run.info.run_id, "threshold", threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=4)
    main(parser.parse_args().n_jobs)
