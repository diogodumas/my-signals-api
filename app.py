# app.py
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import yfinance as yf

app = FastAPI(title="Signals API")

def ta_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]

    # EMAs
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()

    # MACD
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    out = df.copy()
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["macd"] = macd
    out["macd_signal"] = signal
    out["macd_hist"] = hist
    out["rsi"] = rsi
    return out

def make_signal(df: pd.DataFrame) -> dict:
    """
    Usar SOMENTE escalares (último candle) para evitar o erro de 'Series is ambiguous'.
    """
    # Garantir que temos dados suficientes para indicadores
    if len(df) < 50 or df["rsi"].isna().all():
        return {"signal": "neutro", "reason": "dados insuficientes"}

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last

    price = float(last["Close"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    rsi = float(last["rsi"])
    macd = float(last["macd"])
    macd_signal = float(last["macd_signal"])
    macd_hist = float(last["macd_hist"])

    # Regras simples (exemplo):
    # 1) Compra: EMA rápida acima da lenta E MACD acima do signal E RSI entre 40-65
    # 2) Venda: EMA rápida abaixo da lenta OU RSI > 70 OU MACD cruzando para baixo
    # 3) Caso contrário: neutro
    buy = (ema_fast > ema_slow) and (macd > macd_signal) and (40 <= rsi <= 65)
    sell = (ema_fast < ema_slow) or (rsi > 70) or ((macd < macd_signal) and (macd_hist < 0))

    if buy and not sell:
        signal = "compra"
        reason = "tendência curta positiva (EMA12>EMA26), MACD>signal e RSI saudável"
    elif sell and not buy:
        signal = "venda"
        reason = "fraqueza de curto prazo (EMA12<EMA26) ou sobrecompra/cruzamento MACD"
    else:
        signal = "neutro"
        reason = "sem confluência suficiente"

    return {
        "signal": signal,
        "reason": reason,
        "last_price": price,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "rsi": rsi,
        "macd": macd,
        "macd_signal": macd_signal,
    }

@app.get("/signals")
def signals(
    assets: list[str] = Query(..., description="Ex.: assets=BTC-USD&assets=AAPL"),
    interval: str = Query("1h"),
    period: str = Query("30d"),
):
    results = {}
    for symbol in assets:
        try:
            df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
            if df.empty:
                results[symbol] = {
                    "symbol": symbol,
                    "error": f"Sem dados para {symbol} em period={period}, interval={interval}"
                }
                continue

            df = ta_indicators(df)
            sig = make_signal(df)
            results[symbol] = {"symbol": symbol, **sig}

        except Exception as e:
            results[symbol] = {"symbol": symbol, "error": f"{type(e).__name__}: {e}"}

    # 200 mesmo com erros por símbolo; se quiser 500 quando todos falham, mude a lógica abaixo
    return JSONResponse(content=results, status_code=200)
