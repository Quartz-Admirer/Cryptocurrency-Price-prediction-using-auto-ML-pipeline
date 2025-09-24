from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import requests

import torch

from .model import LSTMClassifier


app = FastAPI(title="Inference Service", version="0.1.0")

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")
DATA_PROCESS_URL = os.environ.get("DATA_PROCESS_URL", "http://localhost:8001/data")

# Prefer CUDA if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()


class PredictRequest(BaseModel):
    pair: str = Field(example="BTC/USDT")
    timeframe: str = Field(example="1h")
    limit: Optional[int] = None  # defaults to seq_len from model meta
    run_dir: Optional[str] = None


def _find_latest_run_dir() -> Optional[str]:
    if not os.path.isdir(ARTIFACTS_DIR):
        return None
    run_dirs = [os.path.join(ARTIFACTS_DIR, d) for d in os.listdir(ARTIFACTS_DIR)]
    run_dirs = [d for d in run_dirs if os.path.isdir(d) and os.path.isfile(os.path.join(d, "model.pt"))]
    if not run_dirs:
        return None
    run_dirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return run_dirs[0]


def _load_artifacts(run_dir: Optional[str]) -> Dict[str, Any]:
    if run_dir is None:
        run_dir = _find_latest_run_dir()
    if run_dir is None:
        raise RuntimeError("No trained model artifacts found. Train a model first.")

    with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(run_dir, "scaler.json"), "r", encoding="utf-8") as f:
        scaler = json.load(f)

    model = LSTMClassifier(
        input_size=int(meta["input_size"]),
        hidden_size=int(meta["hidden_size"]),
        num_layers=int(meta["num_layers"]),
        dropout=float(meta["dropout"]),
    )
    state = torch.load(os.path.join(run_dir, "model.pt"), map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    return {"model": model, "meta": meta, "scaler": scaler, "run_dir": run_dir}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    artifacts = _load_artifacts(req.run_dir)
    model: LSTMClassifier = artifacts["model"]
    meta = artifacts["meta"]
    scaler = artifacts["scaler"]

    seq_len = int(meta["seq_len"])
    limit = req.limit or seq_len
    feature_columns = scaler.get("feature_columns", ["open", "high", "low", "close", "volume"])

    resp = requests.post(DATA_PROCESS_URL, json={
        "pair": req.pair,
        "timeframe": req.timeframe,
        "limit": limit,
    }, timeout=30)
    resp.raise_for_status()
    data_dict = resp.json()
    df = pd.DataFrame.from_dict(data_dict)

    if len(df) < seq_len:
        raise RuntimeError("Not enough data for the required sequence length.")

    df_features = df[feature_columns].copy()
    mean = pd.Series(scaler["mean"])
    std = pd.Series(scaler["std"]).replace(0, 1.0)
    df_norm = (df_features - mean) / std

    X = df_norm.iloc[-seq_len:].values.astype(np.float32)
    X = np.expand_dims(X, axis=0)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(torch.tensor(X, device=DEVICE))
        probs = torch.softmax(logits, dim=1).squeeze(0).to("cpu")
        prob_down = float(probs[0].item())
        prob_up = float(probs[1].item())
        pred = int(probs.argmax().item())

    return {
        "pair": req.pair,
        "timeframe": req.timeframe,
        "prob_down": prob_down,
        "prob_up": prob_up,
        "prediction": pred,
        "run_dir": artifacts["run_dir"],
    }


