import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(
    page_title="AI Crypto Scalping Lab",
    page_icon="📈",
    layout="wide"
)

st.title("🚀 AI Crypto Scalping Lab")
st.caption("ماسح العملات الرقمية - تحليل تجريبي دون تداول حقيقي")

COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA",
    "DOGE", "AVAX", "LINK", "LTC", "DOT",
    "BCH", "XLM", "SUI", "AAVE", "UNI",
    "NEAR", "ATOM", "ETC", "FIL", "ICP",
    "HBAR", "OP", "ARB", "INJ", "APT"
]

@st.cache_data(ttl=60)
def get_candles(coin, refresh_key=0):
    url = f"https://api.exchange.coinbase.com/products/{coin}-USD/candles"
    params = {"granularity": 300}
    response = requests.get(
        url,
        params=params,
        timeout=12,
        headers={"User-Agent": "CryptoLab/1.0"}
    )
    response.raise_for_status()
    data = response.json()

    if not data or len(data) < 30:
        return None

    df = pd.DataFrame(
        data,
        columns=["time", "low", "high", "open", "close", "volume"]
    )
    df = df.sort_values("time").reset_index(drop=True)

    for col in ["low", "high", "open", "close", "volume"]:
        df[col] = pd.to_numeric(df[col])

    df["EMA9"] = df["close"].ewm(span=9).mean()
    df["EMA21"] = df["close"].ewm(span=21).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    previous_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    return df.dropna().reset_index(drop=True)


def analyze_coin(coin):
    try:
        df = get_candles(coin)
        if df is None or len(df) < 25:
            return None

        last = df.iloc[-1]
        previous = df.iloc[-2]
        score = 0

        if last["EMA9"] > last["EMA21"]:
            score += 35

        if last["close"] > previous["close"]:
            score += 15

        if 50 <= last["RSI"] <= 70:
            score += 30

        if last["RSI"] < 30 and last["close"] > previous["close"]:
            score += 20

        if score >= 60:
            signal = "إيجابي"
        elif score >= 35:
            signal = "مراقبة"
        else:
            signal = "ضعيف"

        return {
            "العملة": coin,
            "السعر": last["close"],
            "RSI": round(last["RSI"], 2),
            "ATR": round(last["ATR"], 6),
            "القوة": score,
            "الإشارة": signal,
            "data": df
        }

    except Exception:
        return None
