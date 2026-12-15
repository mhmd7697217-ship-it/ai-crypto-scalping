import streamlit as st
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timezone

st.set_page_config(page_title="AI Crypto Scalping Lab", page_icon="📈", layout="wide")
st.title("🧠 AI Crypto Scalping Lab")
st.caption("مختبر تداول تجريبي — لا ينفذ أوامر حقيقية ولا يحتاج مفاتيح API")

with st.sidebar:
    st.header("الإعدادات")
    symbol = st.selectbox("العملة", ["BTC/USDT", "ETH/USDT"])
    timeframe = st.selectbox("الإطار الزمني", ["1m", "5m"], index=1)
    limit = st.slider("عدد الشموع", 100, 500, 300, 50)
    starting_balance = st.number_input("الرصيد الافتراضي (USDT)", 100.0, 100000.0, 1000.0, 100.0)
    risk_pct = st.number_input("المخاطرة لكل صفقة (%)", 0.05, 1.0, 0.25, 0.05)
    fee_pct = st.number_input("رسوم تقديرية لكل جهة (%)", 0.0, 0.5, 0.1, 0.01)
    refresh = st.button("تحديث البيانات")

@st.cache_data(ttl=30)
def load_ohlcv(sym, tf, n, nonce):
    ex = ccxt.binance({"enableRateLimit": True})
    data = ex.fetch_ohlcv(sym, timeframe=tf, limit=n)
    df = pd.DataFrame(data, columns=["timestamp","open","high","low","close","volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df

try:
    df = load_ohlcv(symbol, timeframe, limit, int(datetime.now().timestamp() // 30) if refresh else 0)
    live_ok = True
except Exception as e:
    live_ok = False
    st.error("تعذر جلب بيانات السوق العامة حالياً. تحقق من اتصال الإنترنت أو أعد المحاولة.")
    st.caption(f"تفاصيل تقنية: {e}")
    st.stop()

df["ema9"] = df.close.ewm(span=9, adjust=False).mean()
df["ema21"] = df.close.ewm(span=21, adjust=False).mean()
delta = df.close.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss.replace(0, np.nan)
df["rsi"] = 100 - (100 / (1 + rs))
tr = pd.concat([(df.high-df.low), (df.high-df.close.shift()).abs(), (df.low-df.close.shift()).abs()], axis=1).max(axis=1)
df["atr"] = tr.rolling(14).mean()

last = df.iloc[-1]
prev = df.iloc[-2]
trend = "صاعد" if last.ema9 > last.ema21 else "هابط"
signal = "انتظار"
if last.ema9 > last.ema21 and 50 <= last.rsi <= 70 and last.close > prev.close:
    signal = "شراء تجريبي محتمل"
elif last.ema9 < last.ema21 and 30 <= last.rsi <= 50 and last.close < prev.close:
    signal = "تجنب الشراء / اتجاه هابط"

c1,c2,c3,c4 = st.columns(4)
c1.metric("السعر الأخير", f"{last.close:,.2f} USDT")
c2.metric("الاتجاه", trend)
c3.metric("RSI (14)", f"{last.rsi:.1f}" if pd.notna(last.rsi) else "—")
c4.metric("إشارة القواعد", signal)

st.info("الإشارة آلية مبنية على قواعد EMA/RSI بسيطة وليست توصية أو تنبؤاً. لا تفتح صفقة حقيقية بناءً عليها.")

chart = df.set_index("timestamp")[["close","ema9","ema21"]]
st.subheader("السعر والمتوسطات المتحركة")
st.line_chart(chart)

st.subheader("ملخص السوق")
a,b,c = st.columns(3)
a.metric("حجم آخر شمعة", f"{last.volume:,.4f}")
b.metric("ATR (14)", f"{last.atr:.4f}" if pd.notna(last.atr) else "—")
c.metric("وقت آخر شمعة", str(last.timestamp))

st.subheader("محاكاة مخاطرة صفقة (حساب فقط)")
entry = float(last.close)
stop_distance = float(last.atr * 1.5) if pd.notna(last.atr) else entry * 0.005
risk_amount = starting_balance * risk_pct / 100
qty = risk_amount / stop_distance if stop_distance > 0 else 0
st.write({
    "الرصيد الافتراضي USDT": round(starting_balance, 2),
    "ميزانية المخاطرة USDT": round(risk_amount, 2),
    "سعر دخول افتراضي": round(entry, 4),
    "وقف افتراضي (1.5 ATR)": round(entry - stop_distance, 4),
    "حجم كمية تقديري": round(qty, 6),
    "رسوم تقديرية ذهاباً وإياباً (%)": round(fee_pct * 2, 3),
})
st.caption("حجم الكمية تقديري ولا يراعي كل قيود المنصة أو الانزلاق السعري. لم يتم إرسال أي أمر تداول.")

st.subheader("آخر الشموع")
view = df[["timestamp","open","high","low","close","volume","ema9","ema21","rsi"]].tail(15).copy()
st.dataframe(view, use_container_width=True, hide_index=True)

st.caption("بيانات عامة من Binance عبر CCXT. قد تتأخر أو تتعذر. هذا الإصدار لا يحتوي على تعلم آلي، ولا ينفذ تداولاً، ولا يحفظ سجل صفقات.")
