
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime

st.set_page_config(page_title="AI Crypto Scalping Lab", page_icon="📈", layout="wide")
st.title("🧠 AI Crypto Scalping Lab")
st.caption("مختبر تداول تجريبي — لا ينفذ أوامر حقيقية ولا يحتاج مفاتيح API")

with st.sidebar:
    st.header("الإعدادات")
    symbol = st.selectbox("العملة", ["BTC/USD", "ETH/USD"])
    timeframe = st.selectbox("الإطار الزمني", ["1m", "5m"], index=1)
    limit = st.slider("عدد الشموع", 50, 300, 250, 50)
    starting_balance = st.number_input("الرصيد الافتراضي (USD)", 100.0, 100000.0, 1000.0, 100.0)
    risk_pct = st.number_input("المخاطرة لكل صفقة (%)", 0.05, 1.0, 0.25, 0.05)
    fee_pct = st.number_input("رسوم تقديرية لكل جهة (%)", 0.0, 0.5, 0.1, 0.01)
    refresh = st.button("تحديث البيانات")

@st.cache_data(ttl=30)
def load_ohlcv(sym, tf, n, nonce):
    base = sym.split("/")[0]
    minutes = 1 if tf == "1m" else 5
    errors = []

    # المصدر الأول: Coinbase
    try:
        product = f"{base}-USD"
        response = requests.get(
            f"https://api.exchange.coinbase.com/products/{product}/candles",
            params={"granularity": minutes * 60},
            headers={
                "Accept": "application/json",
                "User-Agent": "AI-Crypto-Scalping-Lab/1.0"
            },
            timeout=15
        )
        response.raise_for_status()
        rows = response.json()

        if not isinstance(rows, list) or not rows:
            raise ValueError("لا توجد شموع متاحة")

        df = pd.DataFrame(
            rows,
            columns=["timestamp", "low", "high", "open", "close", "volume"]
        )
        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], unit="s", utc=True
        )
        df = df.sort_values("timestamp").drop_duplicates("timestamp")
        df = df.tail(n).reset_index(drop=True)

        if len(df) < 30:
            raise ValueError("عدد الشموع المستلمة قليل")

        return df, "Coinbase"

    except Exception as exc:
        errors.append(f"Coinbase: {exc}")

    # المصدر الاحتياطي: Kraken
    try:
        pair = "XBTUSD" if base == "BTC" else "ETHUSD"

        response = requests.get(
            "https://api.kraken.com/0/public/OHLC",
            params={"pair": pair, "interval": minutes},
            headers={"User-Agent": "AI-Crypto-Scalping-Lab/1.0"},
            timeout=15
        )
        response.raise_for_status()
        payload = response.json()

        if payload.get("error"):
            raise ValueError(str(payload["error"]))

        result = payload.get("result", {})
        key = next((k for k in result if k != "last"), None)

        if not key or not result[key]:
            raise ValueError("لا توجد شموع متاحة")

        df = pd.DataFrame(
            result[key],
            columns=[
                "timestamp", "open", "high", "low",
                "close", "vwap", "volume", "count"
            ]
        )

        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        df["timestamp"] = pd.to_datetime(
            df["timestamp"].astype(float), unit="s", utc=True
        )

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.sort_values("timestamp").drop_duplicates("timestamp")
        df = df.tail(n).reset_index(drop=True)

        if len(df) < 30:
            raise ValueError("عدد الشموع المستلمة قليل")

        return df, "Kraken (احتياطي)"

    except Exception as exc:
        errors.append(f"Kraken: {exc}")

    raise RuntimeError(" | ".join(errors))


try:
    df, data_source = load_ohlcv(
        symbol,
        timeframe,
        limit,
        int(datetime.now().timestamp() // 30) if refresh else 0
    )

except Exception as e:
    st.error("تعذر جلب البيانات من المصدرين حالياً.")
    st.caption(str(e))
    st.info("حاول تحديث البيانات بعد قليل.")
    st.stop()


# المؤشرات الفنية
df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()

delta = df["close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss.replace(0, np.nan)
df["rsi"] = 100 - (100 / (1 + rs))

tr = pd.concat([
    df["high"] - df["low"],
    (df["high"] - df["close"].shift()).abs(),
    (df["low"] - df["close"].shift()).abs()
], axis=1).max(axis=1)

df["atr"] = tr.rolling(14).mean()

last = df.iloc[-1]
prev = df.iloc[-2]

trend = "صاعد" if last.ema9 > last.ema21 else "هابط"
signal = "انتظار"

if last.ema9 > last.ema21 and 50 <= last.rsi <= 70 and last.close > prev.close:
    signal = "شراء تجريبي محتمل"

elif last.ema9 < last.ema21 and 30 <= last.rsi <= 50 and last.close < prev.close:
    signal = "تجنب الشراء / اتجاه هابط"


# لوحة العرض
st.success(f"مصدر البيانات الحالي: {data_source}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("السعر الأخير", f"{last.close:,.2f} USD")
c2.metric("الاتجاه", trend)
c3.metric("RSI (14)", f"{last.rsi:.1f}" if pd.notna(last.rsi) else "—")
c4.metric("إشارة القواعد", signal)

st.info(
    "الإشارات مبنية على قواعد فنية بسيطة وليست توصية أو تنبؤاً. "
    "لا تفتح صفقة حقيقية بناءً عليها."
)

st.subheader("السعر والمتوسطات المتحركة")

chart = df.set_index("timestamp")[["close", "ema9", "ema21"]]
st.line_chart(chart)

st.subheader("ملخص السوق")

a, b, c = st.columns(3)

a.metric("حجم آخر شمعة", f"{last.volume:,.4f}")
b.metric("ATR (14)", f"{last.atr:.4f}" if pd.notna(last.atr) else "—")
c.metric("وقت آخر شمعة", str(last.timestamp))


# حساب المخاطرة الافتراضية
st.subheader("محاكاة مخاطرة صفقة")

entry = float(last.close)
stop_distance = (
    float(last.atr * 1.5)
    if pd.notna(last.atr)
    else entry * 0.005
)

risk_amount = starting_balance * risk_pct / 100
qty = risk_amount / stop_distance if stop_distance > 0 else 0

st.write({
    "الرصيد الافتراضي USD": round(starting_balance, 2),
    "ميزانية المخاطرة USD": round(risk_amount, 2),
    "سعر دخول افتراضي": round(entry, 4),
    "وقف افتراضي": round(entry - stop_distance, 4),
    "حجم كمية تقديري": round(qty, 6),
    "رسوم تقديرية ذهاباً وإياباً (%)": round(fee_pct * 2, 3)
})

st.caption(
    "هذا الحساب تقديري ولا يراعي جميع قيود التداول أو الانزلاق السعري."
)

st.subheader("آخر الشموع")

view = df[
    ["timestamp", "open", "high", "low", "close",
     "volume", "ema9", "ema21", "rsi"]
].tail(15)

st.dataframe(view, use_container_width=True, hide_index=True)

st.caption(
    "مصادر البيانات: Coinbase وKraken. "
    "لا يوجد تداول حقيقي أو تعلم آلي فعلي أو سجل صفقات."
)
