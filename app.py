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
st.divider()
st.subheader("🔎 ماسح العملات الرقمية")

col1, col2 = st.columns(2)

with col1:
    selected_interval = st.selectbox(
        "الفاصل الزمني",
        ["5 دقائق"],
        index=0
    )

with col2:
    if st.button("🔄 تحديث الأسعار"):
        st.cache_data.clear()
        st.rerun()

st.info("يجري فحص العملات المتاحة على Coinbase مقابل الدولار USD.")

results = []

progress = st.progress(0)
status = st.empty()

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = {
        executor.submit(analyze_coin, coin): coin
        for coin in COINS
    }

    completed = 0

    for future in as_completed(futures):
        completed += 1
        coin = futures[future]

        status.write(f"فحص {coin} ...")

        result = future.result()

        if result is not None:
            results.append(result)

        progress.progress(completed / len(COINS))

progress.empty()
status.empty()

if results:
    results.sort(
        key=lambda x: x["القوة"],
        reverse=True
    )

    table_data = pd.DataFrame([
        {
            "العملة": r["العملة"],
            "السعر USD": round(r["السعر"], 6),
            "RSI": r["RSI"],
            "ATR": r["ATR"],
            "القوة": r["القوة"],
            "الإشارة": r["الإشارة"]
        }
        for r in results
    ])

    st.success(f"تم تحليل {len(results)} عملة بنجاح")

    st.dataframe(
        table_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📊 تحليل العملة المختارة")

    selected_coin = st.selectbox(
        "اختر العملة",
        [r["العملة"] for r in results]
    )

    selected = next(
        r for r in results
        if r["العملة"] == selected_coin
    )

    df = selected["data"]

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=pd.to_datetime(df["time"], unit="s"),
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="السعر"
    ))

    fig.add_trace(go.Scatter(
        x=pd.to_datetime(df["time"], unit="s"),
        y=df["EMA9"],
        name="EMA 9"
    ))

    fig.add_trace(go.Scatter(
        x=pd.to_datetime(df["time"], unit="s"),
        y=df["EMA21"],
        name="EMA 21"
    ))

    fig.update_layout(
        title=f"{selected_coin}/USD",
        xaxis_title="الوقت",
        yaxis_title="السعر",
        xaxis_rangeslider_visible=False,
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("🛡️ محاكاة إدارة المخاطر")

    capital = st.number_input(
        "رأس المال الافتراضي بالدولار",
        min_value=10.0,
        value=1000.0,
        step=100.0
    )

    risk_percent = st.slider(
        "نسبة المخاطرة الافتراضية %",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1
    )

    risk_amount = capital * risk_percent / 100
    stop_distance = selected["ATR"] * 1.5

    if stop_distance > 0:
        quantity = risk_amount / stop_distance

        st.metric(
            "المبلغ المعرض للمخاطرة",
            f"${risk_amount:.2f}"
        )

        st.metric(
            "مسافة وقف الخسارة الافتراضية",
            f"${stop_distance:.6f}"
        )

        st.metric(
            "الكمية النظرية",
            f"{quantity:.6f}"
        )

    st.caption(
        "هذه حسابات تعليمية افتراضية وليست أوامر تداول."
    )

else:
    st.warning(
        "لم يتم الحصول على بيانات. قد تكون بعض الأزواج غير متاحة "
        "أو أن خدمة البيانات لا تستجيب حالياً."
    )

st.divider()

st.caption(
    "تنبيه: درجة القوة فرز فني تجريبي وليست احتمال نجاح أو توصية استثمارية. "
    "التطبيق لا ينفذ صفقات حقيقية."
)

