"""Stock Signals: a technical + options + news read on a stock or fund, with a Buy/Hold/Sell call.

Data comes from Yahoo Finance through the free yfinance library (no API key).
Run with:  run.bat   (or)   .venv\\Scripts\\streamlit run app.py
"""
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Stock Signals", page_icon="📈", layout="wide")

MARKET_RETURN = 0.08  # long-run average annual stock return used by the simple model
BOND_WORDS = ("bond", "treasury", "government", "muni", "corporate", "income", "fixed")


# ---------------------------------------------------------------- data
@st.cache_data(ttl=900, show_spinner=False)
def load(symbol: str):
    t = yf.Ticker(symbol)
    hist = t.history(period="2y", auto_adjust=True)
    if hist.empty:
        return None
    try:
        info = t.info or {}
    except Exception:
        info = {}
    try:
        news = t.news or []
    except Exception:
        news = []
    return {"hist": hist, "info": info, "news": news, "options": options_summary(t, float(hist["Close"].iloc[-1]))}


def options_summary(t, price):
    """Put/call ratios and implied volatility from the nearest expirations 7-60 days out."""
    try:
        exps = list(t.options)
    except Exception:
        return None
    if not exps:
        return None
    today = date.today()
    chosen = [e for e in exps if 7 <= (date.fromisoformat(e) - today).days <= 60][:3] or exps[:2]
    call_vol = put_vol = call_oi = put_oi = 0.0
    atm_ivs, rows = [], []
    for e in chosen:
        try:
            oc = t.option_chain(e)
        except Exception:
            continue
        c, p = oc.calls, oc.puts
        call_vol += c["volume"].fillna(0).sum(); put_vol += p["volume"].fillna(0).sum()
        call_oi += c["openInterest"].fillna(0).sum(); put_oi += p["openInterest"].fillna(0).sum()
        days = max((date.fromisoformat(e) - today).days, 1)
        atm_c = c.iloc[(c["strike"] - price).abs().argsort()[:1]]
        atm_p = p.iloc[(p["strike"] - price).abs().argsort()[:1]]
        iv = np.nanmean([atm_c["impliedVolatility"].iloc[0], atm_p["impliedVolatility"].iloc[0]])
        if iv and iv > 0.01:
            atm_ivs.append(iv)
        mid = lambda r: (r["bid"].iloc[0] + r["ask"].iloc[0]) / 2 if r["ask"].iloc[0] > 0 else r["lastPrice"].iloc[0]
        rows.append({
            "Expiration": e, "Days": days, "ATM strike": float(atm_c["strike"].iloc[0]),
            "ATM call": float(mid(atm_c)), "ATM put": float(mid(atm_p)),
            "Implied vol": iv, "Expected move ±": price * iv * np.sqrt(days / 365) if iv else np.nan,
        })
    if not rows:
        return None
    return {
        "pcr_volume": put_vol / call_vol if call_vol else np.nan,
        "pcr_oi": put_oi / call_oi if call_oi else np.nan,
        "iv": float(np.mean(atm_ivs)) if atm_ivs else np.nan,
        "table": pd.DataFrame(rows),
    }


@st.cache_data(ttl=900, show_spinner=False)
def treasury_yields():
    out = {}
    for label, sym in [("3-month", "^IRX"), ("5-year", "^FVX"), ("10-year", "^TNX"), ("30-year", "^TYX")]:
        try:
            s = yf.Ticker(sym).history(period="5d")["Close"].dropna()
            out[label] = (float(s.iloc[-1]), float(s.iloc[-1] - s.iloc[-2]) if len(s) > 1 else 0.0)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def news_items(news):
    sia = SentimentIntensityAnalyzer()
    items = []
    for n in news:
        c = n.get("content", n)
        title = c.get("title") or ""
        if not title:
            continue
        summary = c.get("summary") or c.get("description") or ""
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or n.get("link") or "")
        source = (c.get("provider") or {}).get("displayName") or n.get("publisher") or ""
        when = (c.get("pubDate") or "")[:10]
        score = sia.polarity_scores(f"{title}. {summary}")["compound"]
        items.append({"title": title, "url": url, "source": source, "date": when, "score": score})
    return items


def is_bond_fund(info):
    cat = (info.get("category") or "").lower() + " " + (info.get("longName") or info.get("shortName") or "").lower()
    return info.get("quoteType") in ("ETF", "MUTUALFUND") and any(w in cat for w in BOND_WORDS)


# ---------------------------------------------------------------- scoring
def score_signals(price, ma50, ma200, rsi_now, opts, news_avg, analyst_mean):
    """Each factor adds or subtracts points. Returns (rows, total)."""
    rows = []

    def add(factor, reading, pts, why):
        rows.append({"Factor": factor, "Reading": reading, "Points": pts, "Why": why})

    if not np.isnan(ma200):
        above = price > ma200
        add("Long-term trend", f"Price {'above' if above else 'below'} 200-day avg (${ma200:,.2f})",
            1 if above else -1, "Above the 200-day average is treated as an uptrend.")
        cross = ma50 > ma200
        add("50 / 200-day cross", "50-day above 200-day (golden cross)" if cross else "50-day below 200-day (death cross)",
            1 if cross else -1, "Shows whether recent momentum agrees with the long-term trend.")
    else:
        add("Long-term trend", "Less than 200 days of history", 0, "Not enough history to judge.")
    add("Short-term trend", f"Price {'above' if price > ma50 else 'below'} 50-day avg (${ma50:,.2f})",
        0.5 if price > ma50 else -0.5, "Half weight: short-term trends reverse more often.")

    if rsi_now < 30:
        add("RSI (14-day)", f"{rsi_now:.0f}: oversold", 1, "Below 30 often comes before a rebound.")
    elif rsi_now > 70:
        add("RSI (14-day)", f"{rsi_now:.0f}: overbought", -1, "Above 70 often comes before a pullback.")
    else:
        add("RSI (14-day)", f"{rsi_now:.0f}: neutral", 0, "Between 30 and 70 gives no signal.")

    if opts and not np.isnan(opts["pcr_volume"]):
        p = opts["pcr_volume"]
        pts = 0.5 if p < 0.7 else (-0.5 if p > 1.2 else 0)
        mood = "bullish" if pts > 0 else ("bearish" if pts < 0 else "neutral")
        add("Options mood", f"Put/call volume {p:.2f}: {mood}", pts,
            "Under 0.7 means traders favor calls; over 1.2 means they are buying protection.")
    else:
        add("Options mood", "No listed options", 0, "Nothing to read.")

    if news_avg is not None:
        pts = 1 if news_avg > 0.15 else (-1 if news_avg < -0.15 else 0)
        mood = "positive" if pts > 0 else ("negative" if pts < 0 else "mixed / neutral")
        add("News sentiment", f"Average {news_avg:+.2f}: {mood}", pts, "VADER score of recent headlines, from -1 to +1.")
    else:
        add("News sentiment", "No recent news", 0, "Nothing to read.")

    if analyst_mean:
        up = analyst_mean / price - 1
        pts = 1 if up > 0.10 else (-1 if up < -0.05 else 0)
        add("Analyst targets", f"Average target ${analyst_mean:,.2f} ({up:+.1%})", pts,
            "More than 10% upside adds a point; more than 5% downside takes one away.")

    total = sum(r["Points"] for r in rows)
    return rows, total


def verdict(total):
    if total >= 2:
        return "BUY", "#1f8a4c"
    if total <= -2:
        return "SELL", "#c0392b"
    return "HOLD", "#b7791f"


def model_target(price, close, info):
    """Simple 12-month estimate: long-run return nudged by last year's excess return; range = ±1 std dev."""
    rets = np.log(close).diff().dropna()
    vol = float(rets.tail(252).std() * np.sqrt(252))
    trailing = float(close.iloc[-1] / close.iloc[-min(len(close), 253)] - 1)
    if is_bond_fund(info) and info.get("yield"):
        mu, basis = float(info["yield"]), f"bond fund: uses its {info['yield']:.2%} yield as the expected return"
    else:
        mu = MARKET_RETURN + 0.5 * float(np.clip(trailing - MARKET_RETURN, -0.30, 0.30))
        basis = f"8% long-run return, plus half of last year's excess return ({trailing:+.1%} over the year)"
    return {"mid": price * np.exp(mu), "low": price * np.exp(mu - vol), "high": price * np.exp(mu + vol),
            "mu": mu, "vol": vol, "basis": basis}


# ---------------------------------------------------------------- UI
st.title("Stock Signals")
st.caption("Price trend, RSI, options and news, rolled into a Buy / Hold / Sell call and a 12-month price range. "
           "Free Yahoo Finance data, refreshed every 15 minutes.")

with st.sidebar:
    st.subheader("Look up")
    symbol = st.text_input("Ticker symbol", value="AAPL", help="Stocks (AAPL), ETFs (SPY), bond funds (TLT, BND, AGG)").strip().upper()
    st.caption("Try: MSFT, NVDA, SPY, TLT, BND")
    st.divider()
    st.subheader("Treasury yields")
    for label, (y, chg) in treasury_yields().items():
        st.metric(label, f"{y:.2f}%", f"{chg:+.2f}", delta_color="off")

if not symbol:
    st.stop()

with st.spinner(f"Fetching {symbol}…"):
    try:
        data = load(symbol)
    except Exception as e:
        data = None
        st.error(f"Yahoo Finance didn't respond ({e}). Wait a minute and try again.")
if not data:
    st.warning(f"No price data found for **{symbol}**. Check the symbol and try again.")
    st.stop()

hist, info = data["hist"], data["info"]
close = hist["Close"]
price = float(info.get("currentPrice") or info.get("regularMarketPrice") or close.iloc[-1])
ma50_s, ma200_s = close.rolling(50).mean(), close.rolling(200).mean()
rsi_s = rsi(close)
ma50, ma200, rsi_now = float(ma50_s.iloc[-1]), float(ma200_s.iloc[-1]), float(rsi_s.iloc[-1])
opts = data["options"]
news = news_items(data["news"])
news_avg = float(np.mean([n["score"] for n in news])) if news else None
analyst_mean = info.get("targetMeanPrice")

rows, total = score_signals(price, ma50, ma200, rsi_now, opts, news_avg, analyst_mean)
call, color = verdict(total)
tgt = model_target(price, close, info)

name = info.get("longName") or info.get("shortName") or symbol
prev = float(close.iloc[-2]) if len(close) > 1 else price
st.subheader(f"{name} ({symbol})")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Price", f"${price:,.2f}", f"{price / prev - 1:+.2%} today")
c2.metric("RSI (14-day)", f"{rsi_now:.0f}")
c3.metric("50-day average", f"${ma50:,.2f}", f"{price / ma50 - 1:+.1%} vs price", delta_color="off")
c4.metric("200-day average", f"${ma200:,.2f}" if not np.isnan(ma200) else "n/a",
          f"{price / ma200 - 1:+.1%} vs price" if not np.isnan(ma200) else None, delta_color="off")

left, right = st.columns([1, 1.3])
with left:
    st.markdown(
        f"<div style='border:2px solid {color};border-radius:10px;padding:16px 20px'>"
        f"<div style='font-size:13px;letter-spacing:.08em;opacity:.7'>SIGNAL</div>"
        f"<div style='font-size:44px;font-weight:800;color:{color};line-height:1.1'>{call}</div>"
        f"<div style='opacity:.8'>Score {total:+.1f} &nbsp;·&nbsp; Buy at +2 or more, Sell at −2 or less</div></div>",
        unsafe_allow_html=True)
    st.markdown("#### 12-month target")
    if analyst_mean:
        n_a = info.get("numberOfAnalystOpinions") or "?"
        st.metric(f"Analyst average ({n_a} analysts)", f"${analyst_mean:,.2f}", f"{analyst_mean / price - 1:+.1%}")
        st.caption(f"Analyst range: ${info.get('targetLowPrice', 0):,.2f} to ${info.get('targetHighPrice', 0):,.2f}")
    st.metric("Simple model estimate", f"${tgt['mid']:,.2f}", f"{tgt['mid'] / price - 1:+.1%}")
    st.caption(f"Likely range (about 2 in 3 chance): ${tgt['low']:,.2f} to ${tgt['high']:,.2f}. "
               f"Based on {tgt['basis']}; range from {tgt['vol']:.0%} annual volatility.")
with right:
    st.markdown("#### Why")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Points": st.column_config.NumberColumn(format="%+.1f")})

# chart
show = hist.tail(260).index
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
fig.add_trace(go.Scatter(x=show, y=close.loc[show], name="Price", line=dict(width=2)), 1, 1)
fig.add_trace(go.Scatter(x=show, y=ma50_s.loc[show], name="50-day", line=dict(width=1.4, dash="dot")), 1, 1)
fig.add_trace(go.Scatter(x=show, y=ma200_s.loc[show], name="200-day", line=dict(width=1.4, dash="dash")), 1, 1)
fig.add_trace(go.Scatter(x=show, y=rsi_s.loc[show], name="RSI", line=dict(width=1.4)), 2, 1)
for lvl in (30, 70):
    fig.add_hline(y=lvl, line=dict(width=1, dash="dot", color="gray"), row=2, col=1)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.06), hovermode="x unified")
st.plotly_chart(fig, width="stretch")

o_col, n_col = st.columns([1, 1])
with o_col:
    st.markdown("#### Short-term options")
    if opts:
        a, b, c = st.columns(3)
        a.metric("Put/call (volume)", f"{opts['pcr_volume']:.2f}")
        b.metric("Put/call (open interest)", f"{opts['pcr_oi']:.2f}")
        c.metric("Implied volatility", f"{opts['iv']:.0%}" if not np.isnan(opts["iv"]) else "n/a")
        st.dataframe(opts["table"], hide_index=True, width="stretch", column_config={
            "ATM strike": st.column_config.NumberColumn(format="$%.2f"),
            "ATM call": st.column_config.NumberColumn(format="$%.2f"),
            "ATM put": st.column_config.NumberColumn(format="$%.2f"),
            "Implied vol": st.column_config.NumberColumn(format="%.2f"),
            "Expected move ±": st.column_config.NumberColumn(format="$%.2f"),
        })
        st.caption("ATM = at-the-money (strike nearest today's price). Expected move is the ±1 standard deviation "
                   "range the option prices imply by expiration.")
    else:
        st.info("No listed options for this symbol.")
with n_col:
    st.markdown("#### Recent news")
    if news:
        for n in news:
            tag = "🟢" if n["score"] > 0.15 else ("🔴" if n["score"] < -0.15 else "⚪")
            title = n["title"].replace("[", "(").replace("]", ")")
            link = f"[{title}]({n['url']})" if n["url"].startswith("https://") else title
            st.markdown(f"{tag} {link}  \n<span style='opacity:.65;font-size:13px'>{n['source']} · {n['date']} · "
                        f"sentiment {n['score']:+.2f}</span>", unsafe_allow_html=True)
    else:
        st.info("No recent news found.")

if is_bond_fund(info) and info.get("yield"):
    st.info(f"This is a bond fund. Its current yield is {info['yield']:.2%}. Bond fund prices fall when interest rates rise, "
            "so watch the Treasury yields in the sidebar.")

st.divider()
st.caption(f"Data: Yahoo Finance via yfinance, as of {datetime.now():%b %d, %Y %I:%M %p}. Prices may be delayed. "
           "This is a rules-based screen for personal research, not investment advice. The 12-month figures are estimates "
           "with wide uncertainty.")
