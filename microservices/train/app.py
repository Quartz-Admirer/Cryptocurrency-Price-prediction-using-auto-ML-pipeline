from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import requests
import os
import json
import threading
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from .model import LSTMClassifier


ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

DATA_PROCESS_URL = os.environ.get("DATA_PROCESS_URL", "http://localhost:8001/data")


class TrainRequest(BaseModel):
    pair: str = Field(example="BTC/USDT")
    timeframe: str = Field(example="1h")
    limit: int = Field(default=1000, ge=200)
    seq_len: int = Field(default=32, ge=5)
    epochs: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    hidden_size: int = Field(default=64, ge=8)
    num_layers: int = Field(default=1, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=0.8)
    batch_size: int = Field(default=64, ge=8)


class TrainStatus(BaseModel):
    status: str
    current_epoch: int
    total_epochs: int
    message: Optional[str] = None
    device: Optional[str] = None
    progress: Optional[float] = None 


class TrainMetrics(BaseModel):
    train_loss: List[float]
    val_loss: List[float]
    train_acc: List[float]
    val_acc: List[float]


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


app = FastAPI(title="Train Service", version="0.1.0")

_state_lock = threading.Lock()
_train_status: TrainStatus = TrainStatus(status="idle", current_epoch=0, total_epochs=0, device="cpu", progress=0.0)
_train_metrics: TrainMetrics = TrainMetrics(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
_artifacts: Dict[str, Any] = {}


def _build_sequences(df: pd.DataFrame, seq_len: int) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    feature_columns = ["open", "high", "low", "close", "volume"]
    df_features = df[feature_columns].copy()
    labels = df["target"].astype(int).values

    mean = df_features.mean(axis=0)
    std = df_features.std(axis=0).replace(0, 1.0)
    df_norm = (df_features - mean) / std

    X_list = []
    y_list = []
    for end_idx in range(seq_len, len(df_norm)):
        start_idx = end_idx - seq_len
        X_list.append(df_norm.iloc[start_idx:end_idx].values)
        y_list.append(labels[end_idx])

    X = np.stack(X_list) if X_list else np.empty((0, seq_len, len(feature_columns)))
    y = np.array(y_list) if y_list else np.empty((0,))

    scaler = {"mean": mean.to_dict(), "std": std.to_dict(), "feature_columns": feature_columns}
    return X, y, scaler


def _train_loop(config: TrainRequest):
    global _train_status, _train_metrics, _artifacts

    with _state_lock:
        _train_status = TrainStatus(status="fetching", current_epoch=0, total_epochs=config.epochs, device="cpu", progress=0.0)
        _train_metrics = TrainMetrics(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
        _artifacts = {}

    try:
        resp = requests.post(DATA_PROCESS_URL, json={
            "pair": config.pair,
            "timeframe": config.timeframe,
            "limit": config.limit,
        }, timeout=60)
        resp.raise_for_status()
        data_dict = resp.json()
        df = pd.DataFrame.from_dict(data_dict)

        if "target" not in df.columns:
            raise ValueError("Dataframe lacks 'target' column from data_process")

        X, y, data_scaler = _build_sequences(df, seq_len=config.seq_len)
        if len(X) < 100:
            raise ValueError("Not enough sequence samples after processing. Increase 'limit' or reduce 'seq_len'.")

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

        train_ds = SequenceDataset(X_train, y_train)
        val_ds = SequenceDataset(X_val, y_val)
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size)

        cuda_available = torch.cuda.is_available()
        device = torch.device("cuda" if cuda_available else "cpu")
        device_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
        use_amp = cuda_available

        model = LSTMClassifier(
            input_size=X.shape[2],
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        amp_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        with _state_lock:
            _train_status = TrainStatus(
                status="training",
                current_epoch=0,
                total_epochs=config.epochs,
                message=f"device={device} ({device_name}), amp={'on' if use_amp else 'off'}",
                device=str(device),
                progress=0.0,
            )

        for epoch in range(1, config.epochs + 1):
            model.train()
            train_losses = []
            train_correct = 0
            train_total = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                if use_amp:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                train_losses.append(loss.item())

                with torch.no_grad():
                    probs = torch.softmax(logits, dim=1)
                    preds = probs.argmax(dim=1)
                    train_correct += (preds == yb).sum().item()
                    train_total += yb.shape[0]

            model.eval()
            val_losses = []
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                    val_losses.append(loss.item())

                    probs = torch.softmax(logits, dim=1)
                    preds = probs.argmax(dim=1)
                    val_correct += (preds == yb).sum().item()
                    val_total += yb.shape[0]

            epoch_train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            epoch_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
            epoch_train_acc = float(train_correct / max(train_total, 1))
            epoch_val_acc = float(val_correct / max(val_total, 1))

            with _state_lock:
                _train_metrics.train_loss.append(epoch_train_loss)
                _train_metrics.val_loss.append(epoch_val_loss)
                _train_metrics.train_acc.append(epoch_train_acc)
                _train_metrics.val_acc.append(epoch_val_acc)
                _train_status = TrainStatus(
                    status="training",
                    current_epoch=epoch,
                    total_epochs=config.epochs,
                    message=f"device={device} ({device_name}), amp={'on' if use_amp else 'off'}",
                    device=str(device),
                    progress=(epoch / max(config.epochs, 1)),
                )

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        run_name = f"lstm_{config.pair.replace('/', '-')}_{config.timeframe}_{timestamp}"
        run_dir = os.path.join(ARTIFACTS_DIR, run_name)
        os.makedirs(run_dir, exist_ok=True)

        model_path = os.path.join(run_dir, "model.pt")
        torch.save(model.state_dict(), model_path)

        meta = {
            "pair": config.pair,
            "timeframe": config.timeframe,
            "seq_len": config.seq_len,
            "input_size": int(X.shape[2]),
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "metrics": _train_metrics.model_dump(),
        }
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        with open(os.path.join(run_dir, "scaler.json"), "w", encoding="utf-8") as f:
            json.dump(data_scaler, f, ensure_ascii=False, indent=2)

        with _state_lock:
            _artifacts = {"run_dir": run_dir, "model_path": model_path}
            _train_status = TrainStatus(status="completed", current_epoch=config.epochs, total_epochs=config.epochs, device=str(device), progress=1.0)

    except Exception as e:
        with _state_lock:
            _train_status = TrainStatus(status="error", current_epoch=_train_status.current_epoch, total_epochs=_train_status.total_epochs, message=str(e), device=_train_status.device, progress=_train_status.progress)


@app.post("/train/start")
def start_training(req: TrainRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(_train_loop, req)
    return {"message": "Training started"}


@app.get("/train/status", response_model=TrainStatus)
def get_status():
    with _state_lock:
        return _train_status


@app.get("/train/metrics", response_model=TrainMetrics)
def get_metrics():
    with _state_lock:
        return _train_metrics


@app.get("/train/artifacts")
def get_artifacts():
    with _state_lock:
        return _artifacts

