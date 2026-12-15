
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

st.set_page_config(
    page_title="AI Crypto Scalping Lab",
    page_icon="🚀",
    layout="wide"
)

COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA",
    "DOGE", "AVAX", "LINK", "LTC", "DOT",
    "BCH", "XLM", "SUI", "AAVE", "UNI",
    "NEAR", "ATOM", "ETC", "FIL", "ICP",
    "HBAR", "OP", "ARB", "INJ", "APT"
]

st.title("🚀 AI Crypto Scalping Lab")
st.caption("ماسح العملات الرقمية | تحليل تجريبي دون تداول حقيقي")

# -------------------------
# جلب البيانات والمؤشرات
# -------------------------

@st.cache_data(ttl=60)
def get_candles(coin, refresh_key=0):
    url = (
        "https://api.exchange.coinbase.com/"
        f"products/{coin}-USD/candles"
    )

    response = requests.get(
        url,
        params={"granularity": 300},
        headers={"User-Agent": "CryptoLab/1.0"},
        timeout=15
    )

    response.raise_for_status()
    data = response.json()

    if not data or len(data) < 30:
        return None

    df = pd.DataFrame(
        data,
        columns=[
            "time", "low", "high",
            "open", "close", "volume"
        ]
    )

    df = df.sort_values("time").reset_index(drop=True)

    for col in ["low", "high", "open", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["EMA9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = df["close"].diff()

    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()

    rs = gain / loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    df.loc[(gain == 0) & (loss > 0), "RSI"] = 0
    df.loc[(gain == 0) & (loss == 0), "RSI"] = 50

    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)

    return df


# -------------------------
# تحليل BUY و SELL و WAIT
# -------------------------

def analyze_coin(coin, refresh_key=0):
    try:
        df = get_candles(coin, refresh_key)

        if df is None or len(df) < 25:
            return None

        last = df.iloc[-1]
        previous = df.iloc[-2]

        buy_score = 0
        sell_score = 0

        if last["EMA9"] > last["EMA21"]:
            buy_score += 35
        elif last["EMA9"] < last["EMA21"]:
            sell_score += 35

        if last["close"] > previous["close"]:
            buy_score += 15
        elif last["close"] < previous["close"]:
            sell_score += 15

        if 50 <= last["RSI"] <= 70:
            buy_score += 30

        if 30 <= last["RSI"] < 50:
            sell_score += 30

        if last["RSI"] < 30:
            buy_score += 20

        if last["RSI"] > 70:
            sell_score += 20

        if buy_score >= 60 and buy_score > sell_score:
            signal = "BUY"
            score = buy_score

        elif sell_score >= 60 and sell_score > buy_score:
            signal = "SELL"
            score = sell_score

        else:
            signal = "WAIT"
            score = max(buy_score, sell_score)

        return {
            "العملة": coin,
            "السعر": float(last["close"]),
            "RSI": round(float(last["RSI"]), 2),
            "ATR": float(last["ATR"]),
            "القوة": int(score),
            "الإشارة": signal,
            "data": df
        }

    except Exception:
        return None


# -------------------------
# إعدادات الفحص
# -------------------------

st.subheader("🔎 ماسح العملات الرقمية")

col1, col2 = st.columns(2)

with col1:
    signal_filter = st.selectbox(
        "فلترة الإشارات",
        ["الكل", "BUY فقط", "SELL فقط", "WAIT فقط"]
    )

with col2:
    if st.button("🔄 تحديث البيانات"):
        st.cache_data.clear()
        st.rerun()

st.info(
    "مصدر البيانات: Coinbase Exchange API العام. "
    "الإطار الزمني: 5 دقائق."
)

# -------------------------
# فحص العملات
# -------------------------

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
        status.write(
            f"جارٍ فحص {futures[future]} "
            f"({completed}/{len(COINS)})"
        )

        result = future.result()

        if result is not None:
            results.append(result)

        progress.progress(completed / len(COINS))

progress.empty()
status.empty()

# -------------------------
# عرض النتائج
# -------------------------

if results:

    results.sort(
        key=lambda x: x["القوة"],
        reverse=True
    )

    total = len(results)
    buys = sum(r["الإشارة"] == "BUY" for r in results)
    sells = sum(r["الإشارة"] == "SELL" for r in results)
    waits = sum(r["الإشارة"] == "WAIT" for r in results)

    st.success(f"تم تحليل {total} عملة بنجاح")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("العملات", total)
    c2.metric("BUY", buys)
    c3.metric("SELL", sells)
    c4.metric("WAIT", waits)

    st.subheader("🏆 أفضل 5 فرص فنية")

    top_five = results[:5]

    for item in top_five:
        st.write(
            f"**{item['العملة']}** — "
            f"{item['الإشارة']} — "
            f"القوة: {item['القوة']}/80"
        )

    if signal_filter == "BUY فقط":
        filtered = [r for r in results if r["الإشارة"] == "BUY"]

    elif signal_filter == "SELL فقط":
        filtered = [r for r in results if r["الإشارة"] == "SELL"]

    elif signal_filter == "WAIT فقط":
        filtered = [r for r in results if r["الإشارة"] == "WAIT"]

    else:
        filtered = results

    st.subheader("📋 جدول العملات")

    table = pd.DataFrame([
        {
            "العملة": r["العملة"],
            "السعر USD": r["السعر"],
            "RSI": r["RSI"],
            "ATR": r["ATR"],
            "القوة": r["القوة"],
            "الإشارة": r["الإشارة"]
        }
        for r in filtered
    ])

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------
    # الرسم البياني
    # -------------------------

    st.subheader("📊 التحليل الفني")

    selected_coin = st.selectbox(
        "اختر عملة للتحليل",
        [r["العملة"] for r in results]
    )

    selected = next(
        r for r in results
        if r["العملة"] == selected_coin
    )

    df = selected["data"]

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=pd.to_datetime(df["time"], unit="s"),
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="السعر"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(df["time"], unit="s"),
            y=df["EMA9"],
            name="EMA 9"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(df["time"], unit="s"),
            y=df["EMA21"],
            name="EMA 21"
        )
    )

    fig.update_layout(
        title=f"{selected_coin}/USD",
        height=450,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # -------------------------
    # تفاصيل الإشارة
    # -------------------------

    st.subheader("🎯 تفاصيل الإشارة")

    st.write(f"العملة: **{selected_coin}**")
    st.write(f"الإشارة: **{selected['الإشارة']}**")
    st.write(f"القوة الفنية: **{selected['القوة']}/80**")
    st.write(f"RSI: **{selected['RSI']}**")
    st.write(f"السعر: **{selected['السعر']:.8f} USD**")

    # -------------------------
    # محاكاة إدارة المخاطر
    # -------------------------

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
            "المخاطرة الافتراضية",
            f"${risk_amount:.2f}"
        )

        st.metric(
            "مسافة وقف الخسارة",
            f"${stop_distance:.8f}"
        )

        st.metric(
            "الكمية النظرية",
            f"{quantity:.6f}"
        )

    st.caption(
        "الحسابات افتراضية ولا تتضمن الرسوم أو الانزلاق السعري."
    )

    st.caption(
        "آخر تحديث: "
        + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )

else:
    st.error(
        "لم تصل بيانات العملات. حاول تحديث التطبيق لاحقاً."
    )

st.divider()

st.warning(
    "تنبيه: إشارات BUY وSELL وWAIT مبنية على قواعد فنية تجريبية. "
    "درجة القوة ليست احتمال نجاح أو توصية استثمارية. "
    "التطبيق لا ينفذ صفقات حقيقية."
)
