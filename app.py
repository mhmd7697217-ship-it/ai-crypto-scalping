
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from datetime import datetime, timezone

st.set_page_config(
    page_title="AI Crypto Scalping Lab",
    page_icon="📊",
    layout="wide"
)

COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA",
    "DOGE", "AVAX", "LINK", "LTC", "DOT",
    "BCH", "XLM", "SUI", "AAVE", "UNI",
    "NEAR", "ATOM", "ETC", "FIL", "ICP",
    "HBAR", "OP", "ARB", "INJ", "APT"
]

API_URL = "https://api.exchange.coinbase.com"

# -----------------------------
# Session state initialization
# -----------------------------

defaults = {
    "previous_signals": {},
    "signal_history": [],
    "paper_positions": {},
    "closed_trades": [],
    "initialized": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = (
            value.copy() if isinstance(value, (dict, list))
            else value
        )

# -----------------------------
# Data collection
# -----------------------------

@st.cache_data(ttl=60)
def get_market_data(coin):
    url = f"{API_URL}/products/{coin}-USD/candles"

    params = {
        "granularity": 300
    }

    headers = {
        "User-Agent": "Crypto-Scalping-Lab"
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        if not isinstance(data, list) or len(data) < 30:
            return None

        df = pd.DataFrame(
            data,
            columns=[
                "time", "low", "high",
                "open", "close", "volume"
            ]
        )

        df = df.sort_values("time").reset_index(drop=True)

        for column in [
            "low", "high", "open", "close", "volume"
        ]:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        df["time"] = pd.to_datetime(
            df["time"], unit="s", utc=True
        )

        df = df.dropna()

        if len(df) < 30:
            return None

        return df

    except Exception:
        return None


# -----------------------------
# Technical indicators
# -----------------------------

def calculate_indicators(df):
    df = df.copy()

    df["EMA9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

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

    return df


# -----------------------------
# Signal calculation
# -----------------------------

def analyze_coin(coin):
    df = get_market_data(coin)

    if df is None:
        return None

    df = calculate_indicators(df)

    last = df.iloc[-1]
    previous = df.iloc[-2]

    price = float(last["close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    rsi = float(last["RSI"])
    atr = float(last["ATR"]) if pd.notna(last["ATR"]) else 0

    score = 0

    if ema9 > ema21:
        score += 35
    else:
        score -= 35

    if rsi > 50:
        score += 20
    else:
        score -= 20

    if price > ema9:
        score += 20
    else:
        score -= 20

    if price > float(previous["close"]):
        score += 15
    else:
        score -= 15

    if score >= 40:
        signal = "BUY"
    elif score <= -40:
        signal = "SELL"
    else:
        signal = "WAIT"

    confidence = min(95, abs(score))

    return {
        "coin": coin,
        "price": price,
        "signal": signal,
        "score": score,
        "confidence": confidence,
        "rsi": rsi,
        "ema9": ema9,
        "ema21": ema21,
        "atr": atr,
        "df": df
    }


# -----------------------------
# Paper trading
# -----------------------------

def open_paper_position(coin, signal, price):
    if coin in st.session_state.paper_positions:
        return

    if signal not in ["BUY", "SELL"]:
        return

    st.session_state.paper_positions[coin] = {
        "coin": coin,
        "direction": signal,
        "entry_price": price,
        "entry_time": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }


def close_paper_position(coin, price, reason):
    positions = st.session_state.paper_positions

    if coin not in positions:
        return

    position = positions.pop(coin)

    entry = position["entry_price"]
    direction = position["direction"]

    if direction == "BUY":
        pnl_percent = ((price - entry) / entry) * 100
    else:
        pnl_percent = ((entry - price) / entry) * 100

    trade = {
        "coin": coin,
        "direction": direction,
        "entry_price": entry,
        "exit_price": price,
        "pnl_percent": pnl_percent,
        "reason": reason,
        "entry_time": position["entry_time"],
        "exit_time": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    st.session_state.closed_trades.append(trade)


def update_paper_trading(result):
    coin = result["coin"]
    signal = result["signal"]
    price = result["price"]

    positions = st.session_state.paper_positions

    if coin in positions:
        current_direction = positions[coin]["direction"]

        opposite = (
            (current_direction == "BUY" and signal == "SELL")
            or
            (current_direction == "SELL" and signal == "BUY")
        )

        if opposite:
            close_paper_position(
                coin, price, "Opposite signal"
            )

    if coin not in positions and signal in ["BUY", "SELL"]:
        open_paper_position(coin, signal, price)


# -----------------------------
# Signal history and alerts
# -----------------------------

def record_signal(result):
    coin = result["coin"]
    signal = result["signal"]

    previous = st.session_state.previous_signals.get(coin)

    if previous is not None and previous != signal:
        message = (
            f"{coin}: تغيرت الإشارة من {previous} إلى {signal}"
        )

        st.session_state.signal_history.insert(
            0,
            {
                "time": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "coin": coin,
                "old_signal": previous,
                "new_signal": signal
            }
        )

        st.toast(message)

    st.session_state.previous_signals[coin] = signal


# -----------------------------
# Interface
# -----------------------------

st.title("📊 AI Crypto Scalping Lab")

st.caption(
    "مختبر تحليل تجريبي للعملات الرقمية باستخدام بيانات السوق العامة."
)

st.warning(
    "هذا المشروع للتجربة والتعليم فقط. "
    "الإشارات ليست توصيات مالية ولا تمثل احتمالات نجاح حقيقية. "
    "لا توجد صفقات حقيقية."
)

st.sidebar.header("⚙️ إعدادات الفحص")

selected_coins = st.sidebar.multiselect(
    "اختر العملات",
    COINS,
    default=COINS
)

if st.sidebar.button("🔄 تحديث البيانات"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption(
    "الإطار الزمني: 5 دقائق"
)

# -----------------------------
# Run analysis
# -----------------------------

if st.button("🚀 ابدأ فحص السوق", type="primary"):
    results = []

    progress = st.progress(0)
    status = st.empty()

    total = len(selected_coins)

    if total == 0:
        st.warning("اختر عملة واحدة على الأقل.")
    else:
        for index, coin in enumerate(selected_coins):
            status.write(f"جاري فحص {coin}...")

            result = analyze_coin(coin)

            if result is not None:
                results.append(result)

                record_signal(result)
                update_paper_trading(result)

            progress.progress((index + 1) / total)

        st.session_state.last_results = results

        status.success(
            f"انتهى الفحص. العملات المتاحة: {len(results)}"
        )

# -----------------------------
# Display results
# -----------------------------

results = st.session_state.get("last_results", [])

if results:
    st.subheader("📈 نتائج تحليل السوق")

    table_data = []

    for result in results:
        table_data.append({
            "العملة": result["coin"],
            "السعر": result["price"],
            "الإشارة": result["signal"],
            "الدرجة": result["score"],
            "الدرجة المطلقة": result["confidence"],
            "RSI": round(result["rsi"], 2),
            "EMA 9": round(result["ema9"], 6),
            "EMA 21": round(result["ema21"], 6)
        })

    table = pd.DataFrame(table_data)

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )

    buy_count = sum(
        1 for r in results if r["signal"] == "BUY"
    )

    sell_count = sum(
        1 for r in results if r["signal"] == "SELL"
    )

    wait_count = sum(
        1 for r in results if r["signal"] == "WAIT"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("BUY", buy_count)
    c2.metric("SELL", sell_count)
    c3.metric("WAIT", wait_count)

    st.subheader("⭐ أقوى الإشارات حسب الدرجة")

    strongest = sorted(
        results,
        key=lambda x: x["confidence"],
        reverse=True
    )[:5]

    for result in strongest:
        st.write(
            f"**{result['coin']}** — "
            f"{result['signal']} — "
            f"الدرجة: {result['confidence']}"
        )

    st.subheader("📉 الرسم البياني")

    chart_coin = st.selectbox(
        "اختر عملة للرسم",
        [r["coin"] for r in results]
    )

    selected_result = next(
        r for r in results if r["coin"] == chart_coin
    )

    chart_df = selected_result["df"].tail(80)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_df["time"],
            y=chart_df["close"],
            name="Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart_df["time"],
            y=chart_df["EMA9"],
            name="EMA 9"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart_df["time"],
            y=chart_df["EMA21"],
            name="EMA 21"
        )
    )

    fig.update_layout(
        title=f"{chart_coin} - 5 Minute Chart",
        xaxis_title="Time",
        yaxis_title="Price",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# -----------------------------
# Open paper positions
# -----------------------------

st.divider()
st.subheader("💼 الصفقات الافتراضية المفتوحة")

positions = list(
    st.session_state.paper_positions.values()
)

if positions:
    st.dataframe(
        pd.DataFrame(positions),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("لا توجد صفقات افتراضية مفتوحة حالياً.")

# -----------------------------
# Closed trades
# -----------------------------

st.subheader("📚 سجل الصفقات المغلقة")

closed = st.session_state.closed_trades

if closed:
    closed_df = pd.DataFrame(closed)

    st.dataframe(
        closed_df,
        use_container_width=True,
        hide_index=True
    )

    total_pnl = sum(
        trade["pnl_percent"] for trade in closed
    )

    wins = sum(
        1 for trade in closed
        if trade["pnl_percent"] > 0
    )

    losses = sum(
        1 for trade in closed
        if trade["pnl_percent"] < 0
    )

    a, b, c = st.columns(3)

    a.metric("مجموع نسب الربح والخسارة", f"{total_pnl:.2f}%")
    b.metric("الصفقات الرابحة", wins)
    c.metric("الصفقات الخاسرة", losses)

else:
    st.info("لم يتم إغلاق أي صفقة افتراضية بعد.")

# -----------------------------
# Signal alerts history
# -----------------------------

st.subheader("🔔 سجل تغيّر الإشارات")

history = st.session_state.signal_history

if history:
    st.dataframe(
        pd.DataFrame(history),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info(
        "لا توجد تغيّرات مسجلة بعد. "
        "تظهر التنبيهات عند تغيّر الإشارة بين عمليات الفحص."
    )

# -----------------------------
# Footer
# -----------------------------

st.divider()

st.caption(
    "البيانات من Coinbase Public API. "
    "الفحص يعتمد على شموع 5 دقائق. "
    "النتائج تجريبية ولا تشمل الرسوم أو الانزلاق السعري. "
    "السجلات محفوظة داخل جلسة التطبيق فقط."
)
