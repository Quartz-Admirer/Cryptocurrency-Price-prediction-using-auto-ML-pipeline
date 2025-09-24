from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import os
import requests


TRAIN_URL = os.environ.get("TRAIN_URL", "http://localhost:8002")
INFER_URL = os.environ.get("INFER_URL", "http://localhost:8003")


app = FastAPI(title="Auto-Training UI", version="0.1.0")

base_dir = os.path.dirname(__file__)
static_dir = os.path.join(base_dir, "static")
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))
os.makedirs(static_dir, exist_ok=True)
os.makedirs(os.path.join(base_dir, "templates"), exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/train")
def api_train(payload: dict):
    r = requests.post(f"{TRAIN_URL}/train/start", json=payload, timeout=10)
    return r.json()


@app.get("/api/status")
def api_status():
    r = requests.get(f"{TRAIN_URL}/train/status", timeout=10)
    return r.json()


@app.get("/api/metrics")
def api_metrics():
    r = requests.get(f"{TRAIN_URL}/train/metrics", timeout=10)
    return r.json()


@app.post("/api/predict")
def api_predict(payload: dict):
    r = requests.post(f"{INFER_URL}/predict", json=payload, timeout=10)
    return r.json()


