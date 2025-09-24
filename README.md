## Quick Start
Just build and start the containers, then open the UI:
```bash
docker compose up --build -d
# then open http://localhost:8004
```

## Microservices: data_process, train, inference, UI

### Services & Ports (suggested)
- data_process: 8001
- train: 8002
- inference: 8003
- UI: 8004

### Setup
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

### Run services
```bash
# data_process
uvicorn microservices.data_process.app:app --host 0.0.0.0 --port 8001 --reload

# train (uses DATA_PROCESS_URL env)
$env:DATA_PROCESS_URL="http://localhost:8001/data"; uvicorn microservices.train.app:app --host 0.0.0.0 --port 8002 --reload

# inference (uses same DATA_PROCESS_URL)
$env:DATA_PROCESS_URL="http://localhost:8001/data"; uvicorn microservices.inference.app:app --host 0.0.0.0 --port 8003 --reload

# UI (configure service URLs if changed)
$env:TRAIN_URL="http://localhost:8002"; $env:INFER_URL="http://localhost:8003"; uvicorn microservices.UI.app:app --host 0.0.0.0 --port 8004 --reload
```

Open UI at http://localhost:8004

### Docker (recommended)
```bash
docker compose up --build -d
# open http://localhost:8004
```


### Features
- **Automatic data loading**: the `data_process` service fetches OHLCV candles from Binance via `ccxt`, builds a DataFrame, and adds a target label (next candle up or not).
- **Auto training**: the `train` service, triggered from the UI, pulls data from `data_process`, normalizes features, builds sequences for an LSTM, trains the model, and saves artifacts (`model.pt`, `meta.json`, `scaler.json`).
- **Model inference**: the `inference` service picks the latest trained run, requests fresh data from `data_process`, applies the saved scaler, and returns probabilities and the predicted class.
- **Charts and progress**: the UI shows `train/val loss` and `train/val accuracy` charts, a progress bar, and the training device (CPU/GPU).
- **CUDA-first**: if a GPU is available inside the container, training and inference use CUDA and AMP automatically.

### Using the UI
1. Open `http://localhost:8004`.
2. In the “Train” section, set parameters:
   - `Pair` and `Timeframe` (e.g., `BTC/USDT`, `1h`)
   - `Limit` — how many latest candles to load
   - Hyperparameters: `Seq Len`, `Epochs`, `Hidden Size`, `Layers`, `Dropout`, `Batch Size`
3. Click “Start Training”. Training starts in the background:
   - Status shows the stage and `epoch/total`;
   - The device (CPU/GPU) and whether AMP is on are displayed;
   - The progress bar advances as epochs complete;
   - `loss/accuracy` charts update every 2 seconds.
4. After training completes, artifacts are saved to `microservices/artifacts/<run_name>`.
5. In the “Predict” section, set `Pair`, `Timeframe`, `Limit` (usually equal to `Seq Len`) and click “Predict” to get the class and probabilities (`prob_down`, `prob_up`).

### Under the hood
- The UI calls the `train` endpoints:
  - `POST /train/start` — starts background training;
  - `GET /train/status` — returns status with `device` and `progress` (0..1);
  - `GET /train/metrics` — returns metric arrays per epoch.
- `train` calls `data_process` (`POST /data`) to fetch raw data, builds datasets, trains the LSTM, and saves artifacts.
- `inference` locates the latest run under `artifacts`, loads `model.pt` and `meta/scaler`, fetches fresh data from `data_process`, normalizes, and performs a single forward pass.




