
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from datetime import datetime, timezone
from streamlit_autorefresh import st_autorefresh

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
# Session state
# -----------------------------

defaults = {
    "previous_signals": {},
    "signal_history": [],
    "paper_positions": {},
    "closed_trades": [],
    "last_results": [],
    "paper_balance": 1000.0,
    "trade_size": 50.0,
    "last_scan_time": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = (
            value.copy() if isinstance(value, (dict, list))
            else value
        )

# -----------------------------
# Automatic refresh
# -----------------------------

st_autorefresh(
    interval=1000,
    key="automatic_refresh"
)

# -----------------------------
# Market data
# -----------------------------

@st.cache_data(ttl=5)
def get_market_data(coin):
    url = f"{API_URL}/products/{coin}-USD/candles"

    try:
        response = requests.get(
            url,
            params={"granularity": 300},
            headers={"User-Agent": "Crypto-Scalping-Lab"},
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

        for col in ["low", "high", "open", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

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
# Indicators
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

    df["RSI"] = (
        100 - (100 / (1 + rs))
    ).fillna(50)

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
# Analysis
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

    return {
        "coin": coin,
        "price": price,
        "signal": signal,
        "score": score,
        "confidence": min(95, abs(score)),
        "rsi": rsi,
        "ema9": ema9,
        "ema21": ema21,
        "df": df
    }

# -----------------------------
# Portfolio calculations
# -----------------------------

def position_pnl(position, current_price):
    entry = float(position["entry_price"])
    units = float(position["units"])

    if position["direction"] == "BUY":
        return (current_price - entry) * units

    return (entry - current_price) * units


def get_locked_capital():
    return sum(
        float(position.get("notional", 0))
        for position in st.session_state.paper_positions.values()
    )


def get_available_balance():
    return (
        st.session_state.paper_balance
        - get_locked_capital()
    )


def get_unrealized_pnl():
    prices = {
        r["coin"]: r["price"]
        for r in st.session_state.last_results
    }

    total = 0.0

    for coin, position in st.session_state.paper_positions.items():
        price = prices.get(
            coin,
            float(position["entry_price"])
        )
        total += position_pnl(position, price)

    return total


def get_portfolio_value():
    return (
        st.session_state.paper_balance
        + get_unrealized_pnl()
    )

# -----------------------------
# Paper trading
# -----------------------------

def open_paper_position(coin, signal, price):
    if coin in st.session_state.paper_positions:
        return

    if signal not in ["BUY", "SELL"]:
        return

    amount = float(st.session_state.trade_size)

    if get_available_balance() < amount:
        return

    units = amount / price

    st.session_state.paper_positions[coin] = {
        "coin": coin,
        "direction": signal,
        "entry_price": price,
        "notional": amount,
        "units": units,
        "entry_time": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }


def close_paper_position(coin, price, reason):
    positions = st.session_state.paper_positions

    if coin not in positions:
        return

    position = positions.pop(coin)

    pnl = position_pnl(position, price)

    st.session_state.paper_balance += pnl

    notional = float(position.get("notional", 0))

    pnl_percent = (
        (pnl / notional) * 100
        if notional > 0 else 0
    )

    st.session_state.closed_trades.insert(
        0,
        {
            "coin": coin,
            "direction": position["direction"],
            "entry_price": position["entry_price"],
            "exit_price": price,
            "investment": notional,
            "pnl_usd": pnl,
            "pnl_percent": pnl_percent,
            "reason": reason,
            "entry_time": position["entry_time"],
            "exit_time": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }
    )


def update_paper_trading(result):
    coin = result["coin"]
    signal = result["signal"]
    price = result["price"]

    positions = st.session_state.paper_positions

    if coin in positions:
        direction = positions[coin]["direction"]

        opposite = (
            (direction == "BUY" and signal == "SELL")
            or
            (direction == "SELL" and signal == "BUY")
        )

        if opposite:
            close_paper_position(
                coin, price, "Opposite signal"
            )

    if coin not in st.session_state.paper_positions:
        open_paper_position(coin, signal, price)

# -----------------------------
# Signal history
# -----------------------------

def record_signal(result):
    coin = result["coin"]
    signal = result["signal"]

    previous = st.session_state.previous_signals.get(coin)

    if previous is not None and previous != signal:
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

        st.toast(
            f"{coin}: {previous} → {signal}"
        )

    st.session_state.previous_signals[coin] = signal

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.header("⚙️ إعدادات الفحص")

selected_coins = st.sidebar.multiselect(
    "اختر العملات",
    COINS,
    default=COINS
)

st.sidebar.subheader("💵 إعدادات المحفظة")

st.sidebar.number_input(
    "حجم الصفقة بالدولار",
    min_value=10.0,
    max_value=1000.0,
    step=10.0,
    key="trade_size"
)

if st.sidebar.button("🔄 تحديث بيانات السوق"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption("إطار الشموع: 5 دقائق")
st.sidebar.caption("تحديث الشاشة: كل ثانية")
st.sidebar.caption("جلب بيانات المصدر: كل 5 ثوانٍ تقريباً")

# -----------------------------
# Main interface
# -----------------------------

st.title("📊 AI Crypto Scalping Lab")

st.caption(
    "مختبر تجريبي لمتابعة وتحليل العملات الرقمية."
)

st.warning(
    "تداول افتراضي فقط. لا توجد صفقات حقيقية. "
    "الإشارات ليست توصيات مالية ولا تمثل احتمالات نجاح."
)

# -----------------------------
# Automatic analysis
# -----------------------------

results = []

if selected_coins:
    progress = st.progress(0)

    for index, coin in enumerate(selected_coins):
        result = analyze_coin(coin)

        if result is not None:
            results.append(result)
            record_signal(result)
            update_paper_trading(result)

        progress.progress(
            (index + 1) / len(selected_coins)
        )

    progress.empty()

st.session_state.last_results = results

st.session_state.last_scan_time = datetime.now(
    timezone.utc
).strftime("%H:%M:%S UTC")

st.caption(
    f"آخر تحديث: {st.session_state.last_scan_time}"
)

# -----------------------------
# Portfolio dashboard
# -----------------------------

st.divider()
st.subheader("💰 المحفظة الافتراضية")

balance = st.session_state.paper_balance
locked = get_locked_capital()
available = get_available_balance()
unrealized = get_unrealized_pnl()
portfolio_value = get_portfolio_value()

c1, c2 = st.columns(2)
c3, c4 = st.columns(2)

c1.metric(
    "رصيد المحفظة",
    f"${balance:,.2f}"
)

c2.metric(
    "الرصيد المحجوز في الصفقات",
    f"${locked:,.2f}"
)

c3.metric(
    "الرصيد المتاح",
    f"${available:,.2f}"
)

c4.metric(
    "قيمة المحفظة الحالية",
    f"${portfolio_value:,.2f}",
    delta=f"${unrealized:,.2f} ربح/خسارة مفتوحة"
)

st.caption(
    "الرصيد الابتدائي: 1,000 دولار. "
    "الرصيد يتغير فقط عند إغلاق الصفقات الافتراضية."
)

# -----------------------------
# Market results
# -----------------------------

st.subheader("📈 نتائج تحليل السوق")

if results:
    table_data = []

    for result in results:
        table_data.append({
            "العملة": result["coin"],
            "السعر": result["price"],
            "الإشارة": result["signal"],
            "الدرجة": result["score"],
            "RSI": round(result["rsi"], 2),
            "EMA 9": result["ema9"],
            "EMA 21": result["ema21"]
        })

    st.dataframe(
        pd.DataFrame(table_data),
        use_container_width=True,
        hide_index=True
    )

    buy_count = sum(
        r["signal"] == "BUY" for r in results
    )

    sell_count = sum(
        r["signal"] == "SELL" for r in results
    )

    wait_count = sum(
        r["signal"] == "WAIT" for r in results
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("BUY", buy_count)
    c2.metric("SELL", sell_count)
    c3.metric("WAIT", wait_count)

    st.subheader("⭐ أقوى الإشارات")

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

    # -------------------------
    # Chart
    # -------------------------

    st.subheader("📉 الرسم البياني")

    chart_coin = st.selectbox(
        "اختر عملة للرسم",
        [r["coin"] for r in results]
    )

    selected_result = next(
        r for r in results
        if r["coin"] == chart_coin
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
        height=450,
        xaxis_title="Time",
        yaxis_title="Price"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.info("لا توجد بيانات متاحة حالياً.")

# -----------------------------
# Open positions
# -----------------------------

st.divider()
st.subheader("💼 الصفقات الافتراضية المفتوحة")

positions = st.session_state.paper_positions

if positions:
    current_prices = {
        r["coin"]: r["price"]
        for r in results
    }

    open_rows = []

    for coin, position in positions.items():
        current_price = current_prices.get(
            coin,
            position["entry_price"]
        )

        pnl = position_pnl(position, current_price)

        open_rows.append({
            "العملة": coin,
            "الاتجاه": position["direction"],
            "سعر الدخول": position["entry_price"],
            "السعر الحالي": current_price,
            "قيمة الصفقة": position["notional"],
            "الربح/الخسارة بالدولار": round(pnl, 4)
        })

    st.dataframe(
        pd.DataFrame(open_rows),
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
    st.dataframe(
        pd.DataFrame(closed),
        use_container_width=True,
        hide_index=True
    )

    total_pnl = sum(
        trade["pnl_usd"] for trade in closed
    )

    wins = sum(
        trade["pnl_usd"] > 0 for trade in closed
    )

    losses = sum(
        trade["pnl_usd"] < 0 for trade in closed
    )

    a, b, c = st.columns(3)

    a.metric("إجمالي الربح/الخسارة", f"${total_pnl:.2f}")
    b.metric("الصفقات الرابحة", wins)
    c.metric("الصفقات الخاسرة", losses)

else:
    st.info("لم يتم إغلاق أي صفقة افتراضية بعد.")

# -----------------------------
# Alerts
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
    st.info("لا توجد تغيّرات مسجلة حتى الآن.")

# -----------------------------
# Footer
# -----------------------------

st.divider()

st.caption(
    "Coinbase Public API | شموع 5 دقائق | "
    "تحديث الشاشة كل ثانية | "
    "تخزين بيانات السوق المؤقت لمدة 5 ثوانٍ. "
    "الأرباح والخسائر افتراضية ولا تشمل الرسوم أو الانزلاق السعري. "
    "بيانات المحفظة محفوظة داخل جلسة التطبيق فقط."
)
