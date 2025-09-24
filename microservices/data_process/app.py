import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import ccxt

app = FastAPI()
binance = ccxt.binance()

class Data(BaseModel):
    pair: str
    timeframe: str
    limit: int

@app.post("/data")
def data_process(data: Data):
    
    symbol = data.pair
    timeframe = data.timeframe
    limit = data.limit

    ohlcv = binance.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    df.dropna(inplace=True)

    return df.to_dict()