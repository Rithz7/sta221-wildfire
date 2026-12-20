"""Measure prediction latency on real 2021-2024 fires and check API/offline parity.

    PYTHONPATH=src:serving python serving/bench_latency.py --url http://localhost:8000 --label docker
"""
import argparse
import json
import platform
import time
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from data_pipeline.cohort import PROCESSED, ROOT
from features import FEATURES

OUT = ROOT / "serving/results"


def pct(ms):
    ms = np.asarray(ms)
    return {"n": len(ms), "p50_ms": round(float(np.percentile(ms, 50)), 2),
            "p95_ms": round(float(np.percentile(ms, 95)), 2),
            "p99_ms": round(float(np.percentile(ms, 99)), 2), "mean_ms": round(float(ms.mean()), 2)}


def records(frame):
    frame = frame.astype(object).where(frame.notna(), None)
    return frame.to_dict("records")


def offline_probs(bundle, frame):
    raw = bundle["model"].predict_proba(frame)[:, 1]
    return bundle["calibrator"].predict_proba(logit(raw.clip(1e-12, 1 - 1e-12)).reshape(-1, 1))[:, 1]


def main(url, label, n_single, batch_sizes, n_batch, warmup):
    df = pd.read_parquet(PROCESSED / "weather.parquet")
    test = df[df.split == "test2"][FEATURES].sample(n=max(n_single, *batch_sizes), random_state=221)
    bundle = joblib.load(ROOT / "serving/model/forest.joblib")
    bundle["model"][-1].n_jobs = 1
    result = {"label": label, "cpu": platform.processor() or platform.machine(),
              "rows_from": "2021-2024 test fires", "url": url}

    if url is None:  # in-process: model only, no HTTP
        one = [test.iloc[[i]] for i in range(n_single)]
        for f in one[:warmup]:
            offline_probs(bundle, f)
        t = []
        for f in one:
            s = time.perf_counter(); offline_probs(bundle, f); t.append((time.perf_counter() - s) * 1e3)
        result["single"] = pct(t)
        for b in batch_sizes:
            t = []
            for _ in range(n_batch):
                s = time.perf_counter(); offline_probs(bundle, test.iloc[:b]); t.append((time.perf_counter() - s) * 1e3)
            result[f"batch_{b}"] = pct(t) | {"rows_per_sec": round(b / (np.median(t) / 1e3))}
    else:
        rows = records(test)
        with httpx.Client(base_url=url, timeout=60, trust_env=False) as client:
            for r in rows[:warmup]:
                client.post("/predict", json={"fires": [r]})
            wall, server, api_probs = [], [], []
            for r in rows[:n_single]:
                s = time.perf_counter()
                resp = client.post("/predict", json={"fires": [r]})
                wall.append((time.perf_counter() - s) * 1e3)
                resp.raise_for_status()
                server.append(float(resp.headers["X-Process-Time-Ms"]))
                api_probs.append(resp.json()["predictions"][0]["probability"])
            result["single"] = pct(wall) | {"server_p50_ms": round(float(np.median(server)), 2)}
            diff = np.abs(np.array(api_probs) - offline_probs(bundle, test.iloc[:n_single]))
            result["parity_max_abs_diff"] = float(diff.max())
            for b in batch_sizes:
                payload = {"fires": rows[:b]}
                t = []
                for _ in range(n_batch):
                    s = time.perf_counter(); client.post("/predict", json=payload).raise_for_status()
                    t.append((time.perf_counter() - s) * 1e3)
                result[f"batch_{b}"] = pct(t) | {"rows_per_sec": round(b / (np.median(t) / 1e3))}
    print(json.dumps(result, indent=1))
    OUT.mkdir(exist_ok=True)
    (OUT / f"latency_{label}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url")
    p.add_argument("--label", required=True)
    p.add_argument("--n-single", type=int, default=1000)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[100, 1000])
    p.add_argument("--n-batch", type=int, default=50)
    p.add_argument("--warmup", type=int, default=20)
    a = p.parse_args()
    main(a.url, a.label, a.n_single, a.batch_sizes, a.n_batch, a.warmup)
