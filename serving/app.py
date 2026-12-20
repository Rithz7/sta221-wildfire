"""FastAPI service: probability that a newly reported California wildfire reaches 300 acres.

    MODEL_PATH=serving/model/forest.joblib uvicorn serving.app:app --port 8000
"""
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, create_model
from scipy.special import logit

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(__file__), "model/forest.joblib"))
MAX_BATCH = 1000

DESCRIPTIONS = {
    "lat": "Latitude at discovery (decimal degrees)",
    "lon": "Longitude at discovery (decimal degrees)",
    "season_sin": "sin(2*pi*(day_of_year-1)/days_in_year)",
    "season_cos": "cos(2*pi*(day_of_year-1)/days_in_year)",
    "hour": "Discovery hour 0-23, null if unknown",
    "time_missing": "1 if discovery time is unknown",
    "prior_starts": "Earlier ignitions in the same 0.1 degree cell",
    "prior_large_share": "Smoothed share of earlier closed fires in the cell that reached 300 acres",
    "years_since_large": "Years since the cell's last large fire, null if none",
    "wx_imputed": "1 if any gridMET value was filled from the nearest land cell",
    "agency": "NWCG reporting agency, e.g. ST/C&L, FS, BLM",
    "owner": "Land owner description from FPA FOD",
}
# Order and names are fixed by the trained model; checked at startup.
BASE = ["lat", "lon", "season_sin", "season_cos", "hour", "time_missing", "prior_starts",
        "prior_large_share", "years_since_large"]
WEATHER_STATS = {"tmmx": "max", "tmmn": "max", "rmax": "min", "rmin": "min", "vs": "max",
                 "pr": "total", "vpd": "max", "erc": "max", "fm100": "min", "fm1000": "min"}
FEATURES = (BASE + ["wx_imputed"]
            + [f"wx_{v}_{s}" for v, extra in WEATHER_STATS.items() for s in ("last", "mean", extra)
               if f"wx_{v}_{s}" != "wx_pr_mean"]
            + ["agency", "owner"])
CATEGORICAL = {"agency", "owner"}

Fire = create_model("Fire", **{
    name: ((str, Field(description=DESCRIPTIONS.get(name))) if name in CATEGORICAL else
           (Optional[float], Field(None, description=DESCRIPTIONS.get(name, "gridMET 7-day summary before discovery"))))
    for name in FEATURES})


class PredictRequest(BaseModel):
    fires: list[Fire] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    probability: float = Field(description="Platt-calibrated probability of reaching 300 acres")
    raw_score: float = Field(description="Uncalibrated random-forest score")
    top10_flag: bool = Field(description="Score is in the riskiest 10% (threshold set on 2011-2015)")


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    model_version: str


state = {}


@asynccontextmanager
async def lifespan(app):
    bundle = joblib.load(MODEL_PATH)
    if list(bundle["features"]) != FEATURES:
        raise RuntimeError("Model features do not match the API schema")
    bundle["model"][-1].n_jobs = 1  # one request = one core; scale with workers
    state.update(bundle)
    yield
    state.clear()


app = FastAPI(title="Will It Grow? wildfire escalation API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.3f}"
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model")
def model_info():
    return {"model": "RandomForestClassifier + Platt calibration", "params": state["params"],
            "features": FEATURES, "top10_threshold": state["top10_threshold"],
            "mlflow_run_id": state["mlflow_run_id"], "test_metrics": state["test_metrics"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    frame = pd.DataFrame([f.model_dump() for f in req.fires], columns=FEATURES)
    numeric = [c for c in FEATURES if c not in CATEGORICAL]
    frame[numeric] = frame[numeric].astype(float)
    raw = state["model"].predict_proba(frame)[:, 1]
    logits = logit(raw.clip(1e-12, 1 - 1e-12)).reshape(-1, 1)
    prob = state["calibrator"].predict_proba(logits)[:, 1]
    return PredictResponse(
        predictions=[Prediction(probability=p, raw_score=r, top10_flag=bool(p >= state["top10_threshold"]))
                     for p, r in zip(prob.tolist(), raw.tolist())],
        model_version=state["mlflow_run_id"])
