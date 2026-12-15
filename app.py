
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

# -------------------------
# تخزين بيانات الجلسة
# -------------------------

defaults = {
    "previous_signals": {},
    "signal_history": [],
    "paper_positions": {},
    "closed_trades": [],
    "initialized": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value.copy()

st.title("🚀 AI Crypto Scalping Lab")
st.caption("مختبر تحليل وسكالبينغ تجريبي دون تداول حقيقي")

# -------------------------
# إعداد حجم الصفقة الافتراضية
# -------------------------

paper_size = st.number_input(
    "حجم الصفقة الافتراضية بالدولار",
    min_value=10.0,
    max_value=10000.0,
    value=100.0,
    step=10.0
)

# -------------------------
# جلب بيانات Coinbase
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
    return df.dropna().reset_index(drop=True)


# -------------------------
# تحليل العملات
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
# تسجيل تغير الإشارات
# -------------------------

def process_signals(results):
    previous = st.session_state.previous_signals

    if not st.session_state.initialized:
        for r in results:
            previous[r["العملة"]] = r["الإشارة"]

        st.session_state.initialized = True
        return

    for r in results:
        coin = r["العملة"]
        new_signal = r["الإشارة"]
        old_signal = previous.get(coin)

        if old_signal is not None and old_signal != new_signal:
            now = datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )

            st.session_state.signal_history.insert(
                0,
                {
                    "الوقت": now,
                    "العملة": coin,
                    "الإشارة السابقة": old_signal,
                    "الإشارة الجديدة": new_signal,
                    "السعر": r["السعر"]
                }
            )

            st.toast(
                f"{coin}: تغيرت الإشارة من {old_signal} إلى {new_signal}"
            )

            positions = st.session_state.paper_positions
            closed = st.session_state.closed_trades

            current_position = positions.get(coin)

            # إغلاق الصفقة عند ظهور إشارة معاكسة
            if (
                current_position is not None
                and current_position["side"] != new_signal
                and new_signal in ["BUY", "SELL"]
            ):
                entry = current_position["entry"]
                qty = current_position["quantity"]
                side = current_position["side"]

                if side == "BUY":
                    pnl = (r["السعر"] - entry) * qty
                else:
                    pnl = (entry - r["السعر"]) * qty

                closed.insert(
                    0,
                    {
                        "العملة": coin,
                        "النوع": side,
                        "سعر الدخول": entry,
                        "سعر الخروج": r["السعر"],
                        "الربح/الخسارة": pnl,
                        "وقت الإغلاق": now
                    }
                )

                del positions[coin]

            # فتح صفقة افتراضية جديدة عند ظهور BUY أو SELL
            if (
                new_signal in ["BUY", "SELL"]
                and coin not in positions
            ):
                positions[coin] = {
                    "side": new_signal,
                    "entry": r["السعر"],
                    "quantity": paper_size / r["السعر"],
                    "time": now
                }

        previous[coin] = new_signal


# -------------------------
# تشغيل الفحص
# -------------------------

st.subheader("🔎 ماسح العملات")

col1, col2 = st.columns(2)

with col1:
    signal_filter = st.selectbox(
        "فلترة الإشارات",
        ["الكل", "BUY فقط", "SELL فقط", "WAIT فقط"]
    )

with col2:
    refresh = st.button("🔄 تحديث الأسعار")

if refresh:
    st.cache_data.clear()

refresh_key = (
    int(datetime.now().timestamp()) if refresh else 0
)

st.info(
    "مصدر البيانات Coinbase | إطار زمني 5 دقائق"
)

results = []
progress = st.progress(0)
status = st.empty()

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = {
        executor.submit(analyze_coin, coin, refresh_key): coin
        for coin in COINS
    }

    completed = 0

    for future in as_completed(futures):
        completed += 1
        status.write(
            f"فحص {futures[future]} "
            f"({completed}/{len(COINS)})"
        )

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

    process_signals(results)

    buys = sum(r["الإشارة"] == "BUY" for r in results)
    sells = sum(r["الإشارة"] == "SELL" for r in results)
    waits = sum(r["الإشارة"] == "WAIT" for r in results)

    st.success(
        f"تم تحليل {len(results)} عملة بنجاح"
    )

    a, b, c, d = st.columns(4)
    a.metric("العملات", len(results))
    b.metric("BUY", buys)
    c.metric("SELL", sells)
    d.metric("WAIT", waits)

    # -------------------------
    # أفضل الفرص
    # -------------------------

    st.subheader("🏆 أفضل 5 فرص فنية")

    for r in results[:5]:
        st.write(
            f"**{r['العملة']}** | "
            f"{r['الإشارة']} | "
            f"{r['القوة']}/80 | "
            f"${r['السعر']:.8f}"
        )

    # -------------------------
    # جدول العملات
    # -------------------------

    st.subheader("📋 جدول العملات")

    if signal_filter == "BUY فقط":
        filtered = [r for r in results if r["الإشارة"] == "BUY"]
    elif signal_filter == "SELL فقط":
        filtered = [r for r in results if r["الإشارة"] == "SELL"]
    elif signal_filter == "WAIT فقط":
        filtered = [r for r in results if r["الإشارة"] == "WAIT"]
    else:
        filtered = results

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
        "اختر العملة",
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

    st.write(f"الإشارة الحالية: **{selected['الإشارة']}**")
    st.write(f"القوة الفنية: **{selected['القوة']}/80**")
    st.write(f"RSI: **{selected['RSI']}**")

    # -------------------------
    # سجل تغير الإشارات
    # -------------------------

    st.subheader("🔔 سجل التنبيهات")

    if st.session_state.signal_history:
        st.dataframe(
            pd.DataFrame(
                st.session_state.signal_history
            ),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "لم تتغير أي إشارة منذ بدء المراقبة."
        )

    # -------------------------
    # الصفقات المفتوحة
    # -------------------------

    st.subheader("📂 الصفقات التجريبية المفتوحة")

    positions = st.session_state.paper_positions

    if positions:
        open_rows = []

        for coin, pos in positions.items():
            current = next(
                (r["السعر"] for r in results if r["العملة"] == coin),
                pos["entry"]
            )

            if pos["side"] == "BUY":
                unrealized = (
                    current - pos["entry"]
                ) * pos["quantity"]
            else:
                unrealized = (
                    pos["entry"] - current
                ) * pos["quantity"]

            open_rows.append({
                "العملة": coin,
                "النوع": pos["side"],
                "سعر الدخول": pos["entry"],
                "السعر الحالي": current,
                "الربح/الخسارة غير المحققة": unrealized
            })

        st.dataframe(
            pd.DataFrame(open_rows),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "لا توجد صفقات تجريبية مفتوحة."
        )

    # -------------------------
    # الصفقات المغلقة
    # -------------------------

    st.subheader("📚 سجل الصفقات التجريبية المغلقة")

    closed = st.session_state.closed_trades

    if closed:
        closed_df = pd.DataFrame(closed)

        st.dataframe(
            closed_df,
            use_container_width=True,
            hide_index=True
        )

        total_pnl = sum(
            trade["الربح/الخسارة"]
            for trade in closed
        )

        st.metric(
            "صافي الربح/الخسارة التجريبي",
            f"${total_pnl:.2f}"
        )
    else:
        st.info(
            "ستظهر الصفقات هنا بعد إغلاقها بإشارة معاكسة."
        )

    # -------------------------
    # إدارة المخاطر
    # -------------------------

    st.subheader("🛡️ محاكاة إدارة المخاطر")

    capital = st.number_input(
        "رأس المال الافتراضي بالدولار",
        min_value=10.0,
        value=1000.0,
        step=100.0
    )

    risk_percent = st.slider(
        "نسبة المخاطرة %",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1
    )

    risk_amount = capital * risk_percent / 100
    stop_distance = selected["ATR"] * 1.5

    if stop_distance > 0:
        quantity = risk_amount / stop_distance

        st.metric("المخاطرة الافتراضية", f"${risk_amount:.2f}")
        st.metric("مسافة وقف الخسارة", f"${stop_distance:.8f}")
        st.metric("الكمية النظرية", f"{quantity:.6f}")

    st.caption(
        "الأرباح والخسائر هنا لا تشمل الرسوم أو الانزلاق السعري."
    )

else:
    st.error(
        "تعذر جلب بيانات العملات. حاول التحديث لاحقاً."
    )

st.divider()

st.warning(
    "هذا مختبر تعليمي تجريبي. إشارات BUY وSELL ليست توصيات. "
    "البيع هنا محاكاة لمركز افتراضي، وليس بيعاً حقيقياً أو اقتراضاً. "
    "لا ينفذ التطبيق أي أوامر تداول."
)

st.caption(
    "سجل الإشارات والصفقات محفوظ في جلسة التطبيق الحالية فقط، "
    "وقد يُمسح عند إعادة تشغيل التطبيق أو انتهاء الجلسة."
)
