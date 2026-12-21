#!/usr/bin/env python3
"""
24-hour scanner: Zero-Lag MA Trend Levels (ChartPrime port) + Traditional Pivots.
For FX, gold, oil and crypto. Covers Asia, London and New York sessions.
Sends alerts to Discord via webhook. Designed to run on GitHub Actions.

Env vars (all optional except DISCORD_WEBHOOK_URL):
  DISCORD_WEBHOOK_URL  Discord webhook (GitHub secret)
  INTERVAL             yfinance interval, default 15m
  PERIOD               yfinance history, default 60d (15m max)
  ZLMA_LENGTH          default 15
  LOOKBACK_BARS        recent closed bars to check, default 2
  ONLY_CONFLUENCE      true = alert only when a pivot is near the signal
  CONFLUENCE_ATR       "near" distance in ATR, default 0.5
  SYMBOLS              override list, e.g. "GC=F:XAUUSD:ny,BTC-USD:BTCUSD:utc"

Pivots are DAILY, from the previous trading day's high/low/close.
Day boundary: "ny" = 17:00 New York (FX / gold / oil convention), "utc" = 00:00 UTC (crypto).
All times are UTC.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
INTERVAL = os.getenv("INTERVAL", "15m")
PERIOD = os.getenv("PERIOD", "60d")
LENGTH = int(os.getenv("ZLMA_LENGTH", "15"))
ATR_LEN = 200
LOOKBACK = int(os.getenv("LOOKBACK_BARS", "2"))
ONLY_CONFLUENCE = os.getenv("ONLY_CONFLUENCE", "false").lower() == "true"
CONFLUENCE_ATR = float(os.getenv("CONFLUENCE_ATR", "0.5"))
STATE_FILE = Path("state/sent.json")

# Trade plan settings
SL_MODE = os.getenv("SL_MODE", "structure").lower()        # structure | atr
SL_BUFFER_ATR = float(os.getenv("SL_BUFFER_ATR", "0.25"))  # buffer beyond structure, in ATR
SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "2.0"))       # stop distance when SL_MODE=atr
MIN_RISK_ATR = float(os.getenv("MIN_RISK_ATR", "1.0"))     # stop is never closer than this
_rr = [float(x) for x in os.getenv("TP_RR", "1.5,3").split(",") if x.strip()]
TP_RR = (_rr + [_rr[0] * 2])[:2]                           # TP1 / TP2 in R multiples

LEVEL_ORDER = ["S5", "S4", "S3", "S2", "S1", "P", "R1", "R2", "R3", "R4", "R5"]


# ----------------------------------------------------------------------------
# Symbols
# ----------------------------------------------------------------------------
def load_symbols():
    """Returns list of (yahoo_symbol, display_name, day_anchor)."""
    env = os.getenv("SYMBOLS")
    rows = []
    if env:
        for item in env.split(","):
            rows.append([p.strip() for p in item.split(":")])
    else:
        for line in Path("symbols.txt").read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                rows.append([p.strip() for p in line.split(",")])
    out = []
    for r in rows:
        yahoo = r[0]
        name = r[1] if len(r) > 1 else yahoo
        anchor = (r[2] if len(r) > 2 else "ny").lower()
        out.append((yahoo, name, anchor))
    return out


def interval_minutes():
    if INTERVAL.endswith("m"):
        return int(INTERVAL[:-1])
    if INTERVAL.endswith("h"):
        return int(INTERVAL[:-1]) * 60
    raise ValueError("Only minute/hour intervals are supported")


def session_of(ts):
    """Approximate session from UTC hour (shifts ~1h with daylight saving)."""
    h = ts.hour
    if h < 7:
        return "Asia"
    if h < 12:
        return "London"
    if h < 16:
        return "London/NY overlap"
    if h < 21:
        return "New York"
    return "Late NY / Rollover"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def to_utc_naive(df):
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert("UTC").tz_localize(None)
    return df


def drop_incomplete_bar(df):
    if df.empty:
        return df
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if df.index[-1] + timedelta(minutes=interval_minutes()) > now:
        return df.iloc[:-1]
    return df


def fetch(symbols):
    import yfinance as yf

    tickers = [s[0] for s in symbols]
    raw = yf.download(
        tickers, period=PERIOD, interval=INTERVAL, group_by="ticker",
        auto_adjust=False, progress=False, threads=True,
    )
    out = {}
    for yahoo, name, anchor in symbols:
        try:
            df = raw[yahoo] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
            df = to_utc_naive(df)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = drop_incomplete_bar(df)
            if len(df) >= 250:
                out[name] = (df, anchor)
            else:
                print(f"[skip] {name} ({yahoo}): only {len(df)} bars")
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {name} ({yahoo}): {e}")
    return out


# ----------------------------------------------------------------------------
# Indicator 1: Zero-Lag MA Trend Levels (port of ChartPrime Pine v5 script)
# ----------------------------------------------------------------------------
def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def zlma_trend_levels(df):
    c, h, l = df["close"], df["high"], df["low"]
    ema = c.ewm(span=LENGTH, adjust=False).mean()
    correction = c + (c - ema)
    zlma = correction.ewm(span=LENGTH, adjust=False).mean()

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = rma(tr, ATR_LEN)

    sig_up = (zlma > ema) & (zlma.shift(1) <= ema.shift(1))
    sig_dn = (zlma < ema) & (zlma.shift(1) >= ema.shift(1))

    n = len(df)
    top = np.full(n, np.nan)
    bot = np.full(n, np.nan)
    t = b = np.nan
    zl, a = zlma.to_numpy(), atr.to_numpy()
    up_a, dn_a = sig_up.to_numpy(), sig_dn.to_numpy()
    for i in range(n):
        if up_a[i]:
            t, b = zl[i], zl[i] - a[i]
        elif dn_a[i]:
            t, b = zl[i] + a[i], zl[i]
        top[i], bot[i] = t, b
    top_s = pd.Series(top, index=df.index)
    bot_s = pd.Series(bot, index=df.index)

    sig_any = sig_up | sig_dn
    no_sig = ~sig_any & ~sig_any.shift(1, fill_value=False)
    lbl_dn = (h < bot_s) & (h.shift(1) >= bot_s.shift(1)) & no_sig & (ema > zlma)
    lbl_up = (l > top_s) & (l.shift(1) <= top_s.shift(1)) & no_sig & (ema < zlma)

    return pd.DataFrame({
        "ema": ema, "zlma": zlma, "atr": atr, "top": top_s, "bot": bot_s,
        "sig_up": sig_up, "sig_dn": sig_dn, "lbl_up": lbl_up, "lbl_dn": lbl_dn,
    })


# ----------------------------------------------------------------------------
# Indicator 2: Traditional daily pivots (previous trading day)
# ----------------------------------------------------------------------------
def trading_day_keys(index, anchor):
    """Label each bar with its trading-day date. Index is naive UTC."""
    if anchor == "utc":
        return index.normalize()
    ny = index.tz_localize("UTC").tz_convert("America/New_York")
    return (ny - pd.Timedelta(hours=17)).tz_localize(None).normalize()


def traditional_pivots(df, anchor):
    keys = trading_day_keys(df.index, anchor)
    daily = df.groupby(keys).agg({"high": "max", "low": "min", "close": "last"})
    prev = daily.shift(1).reindex(keys)
    prev.index = df.index
    H, L, C = prev["high"], prev["low"], prev["close"]

    P = (H + L + C) / 3
    return pd.DataFrame({
        "P": P,
        "R1": P * 2 - L,           "S1": P * 2 - H,
        "R2": P + (H - L),         "S2": P - (H - L),
        "R3": P * 2 + (H - 2 * L), "S3": P * 2 - (2 * H - L),
        "R4": P * 3 + (H - 3 * L), "S4": P * 3 - (3 * H - L),
        "R5": P * 4 + (H - 4 * L), "S5": P * 4 - (4 * H - L),
    })


# ----------------------------------------------------------------------------
# Scan
# ----------------------------------------------------------------------------
def trade_plan(direction, entry, atr, box_bot, box_top, bar_low, bar_high):
    """Entry = signal bar close. Stop beyond the trend-level box / bar extreme."""
    buf = SL_BUFFER_ATR * atr
    if direction == "bull":
        if SL_MODE == "atr":
            sl = entry - SL_ATR_MULT * atr
        else:
            sl = min(x for x in (box_bot, bar_low) if not np.isnan(x)) - buf
        sl = min(sl, entry - MIN_RISK_ATR * atr)
        risk = entry - sl
        tps = [entry + r * risk for r in TP_RR]
    else:
        if SL_MODE == "atr":
            sl = entry + SL_ATR_MULT * atr
        else:
            sl = max(x for x in (box_top, bar_high) if not np.isnan(x)) + buf
        sl = max(sl, entry + MIN_RISK_ATR * atr)
        risk = sl - entry
        tps = [entry - r * risk for r in TP_RR]
    return {"entry": entry, "sl": sl, "tp": tps, "rr": TP_RR, "risk": risk, "risk_atr": risk / atr}


def plan_fields(a, fmt):
    p = a["plan"]
    side = "LONG 🟢" if a["direction"] == "bull" else "SHORT 🔴"
    fields = [
        {"name": f"{side} entry", "value": fmt(p["entry"]), "inline": True},
        {"name": "🛑 Stop loss", "value": fmt(p["sl"]), "inline": True},
        {"name": "Risk", "value": f"{fmt(p['risk'])} ({p['risk_atr']:.1f} ATR)", "inline": True},
        {"name": f"🎯 TP1 ({p['rr'][0]:g}R)", "value": fmt(p["tp"][0]), "inline": True},
        {"name": f"🎯 TP2 ({p['rr'][1]:g}R)", "value": fmt(p["tp"][1]), "inline": True},
    ]
    nxt = a["next_res"] if a["direction"] == "bull" else a["next_sup"]
    if nxt:
        r_mult = abs(nxt[0] - p["entry"]) / p["risk"]
        warn = " ⚠ before TP1" if r_mult < p["rr"][0] else ""
        fields.append({"name": "Next pivot in path", "value": f"{nxt[1]} {fmt(nxt[0])} = {r_mult:.1f}R{warn}", "inline": True})
    return fields


EVENTS = [
    ("sig_up", "ZLMA Bullish Cross", "bull", "🟢"),
    ("sig_dn", "ZLMA Bearish Cross", "bear", "🔴"),
    ("lbl_up", "Trend Level ▲ (bull breakout above level)", "bull", "🔼"),
    ("lbl_dn", "Trend Level ▼ (bear breakdown below level)", "bear", "🔽"),
]


def analyze(name, df, anchor, lookback=None):
    lookback = lookback or LOOKBACK
    ind = zlma_trend_levels(df)
    piv = traditional_pivots(df, anchor)
    alerts = []

    for i in range(len(df) - lookback, len(df)):
        row, prow, bar = ind.iloc[i], piv.iloc[i], df.iloc[i]
        if prow.isna().any():
            continue
        close, atr = float(bar["close"]), float(row["atr"])
        levels = {k: float(prow[k]) for k in LEVEL_ORDER}

        near = {
            k: v for k, v in levels.items()
            if abs(v - close) <= CONFLUENCE_ATR * atr
            or (not np.isnan(row["bot"]) and row["bot"] <= v <= row["top"])
        }
        above = sorted([(v, k) for k, v in levels.items() if v > close])
        below = sorted([(v, k) for k, v in levels.items() if v <= close], reverse=True)
        ts = df.index[i]

        for col, label, direction, emoji in EVENTS:
            if not bool(row[col]):
                continue
            if ONLY_CONFLUENCE and not near:
                continue
            alerts.append({
                "symbol": name, "kind": label, "direction": direction, "emoji": emoji,
                "date": ts.strftime("%Y-%m-%d %H:%M"),
                "session": session_of(ts),
                "close": close, "atr": atr,
                "box": (float(row["bot"]), float(row["top"])),
                "next_res": above[0] if above else None,
                "next_sup": below[0] if below else None,
                "pivot": levels["P"],
                "near": near,
                "plan": trade_plan(
                    direction, close, atr, float(row["bot"]), float(row["top"]),
                    float(bar["low"]), float(bar["high"])),
            })
    return alerts


# ----------------------------------------------------------------------------
# Discord + dedupe state
# ----------------------------------------------------------------------------
def fmt(x):
    d = 5 if abs(x) < 20 else 2   # FX majors need 5 decimals
    return f"{x:,.{d}f}"


def to_embed(a):
    fields = [
        {"name": "Session", "value": a["session"], "inline": True},
        {"name": "Trend level box", "value": f"{fmt(a['box'][0])} – {fmt(a['box'][1])}", "inline": True},
        {"name": "ATR(200)", "value": fmt(a["atr"]), "inline": True},
        {"name": "Daily pivot", "value": fmt(a["pivot"]), "inline": True},
    ]
    if a["next_res"]:
        fields.append({"name": "Next resistance", "value": f"{a['next_res'][1]} {fmt(a['next_res'][0])}", "inline": True})
    if a["next_sup"]:
        fields.append({"name": "Next support", "value": f"{a['next_sup'][1]} {fmt(a['next_sup'][0])}", "inline": True})
    if a["near"]:
        txt = ", ".join(f"{k} {fmt(v)}" for k, v in a["near"].items())
        fields.append({"name": "⚡ Pivot confluence", "value": txt, "inline": False})
    return {
        "title": f"{a['emoji']} {a['symbol']} — {a['kind']}",
        "description": f"Close **{fmt(a['close'])}** · bar {a['date']} UTC",
        "color": 0x30D453 if a["direction"] == "bull" else 0x4043F1,
        "fields": plan_fields(a, fmt) + fields,
        "footer": {"text": "ZLMA Trend Levels + Daily Pivots | Entry = bar close. Not financial advice."},
    }


def send_discord(alerts):
    embeds = [to_embed(a) for a in alerts]
    for i in range(0, len(embeds), 10):
        payload = {"content": "📡 **Scanner alerts**" if i == 0 else None, "embeds": embeds[i:i + 10]}
        for _ in range(3):
            r = requests.post(WEBHOOK, json=payload, timeout=20)
            if r.status_code == 429:
                time.sleep(float(r.json().get("retry_after", 2)) + 0.5)
                continue
            r.raise_for_status()
            break
        time.sleep(1)


def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save_state(state):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    state = {k: v for k, v in state.items() if v >= cutoff}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True))


def main():
    symbols = load_symbols()
    print(f"Scanning {len(symbols)} markets | interval={INTERVAL} | daily pivots")
    data = fetch(symbols)

    state = load_state()
    new_alerts = []
    for name, (df, anchor) in data.items():
        try:
            for a in analyze(name, df, anchor):
                key = f"{name}|{a['kind']}|{a['date']}"
                if key not in state:
                    new_alerts.append(a)
                    state[key] = datetime.now(timezone.utc).isoformat()
        except Exception as e:  # noqa: BLE001
            print(f"[error] {name}: {e}")

    print(f"{len(new_alerts)} new alert(s)")
    for a in new_alerts:
        print(f"  {a['symbol']:<7} {a['kind']} @ {fmt(a['close'])} ({a['date']} UTC, {a['session']})")

    if new_alerts:
        if WEBHOOK:
            send_discord(new_alerts)
        else:
            print("DISCORD_WEBHOOK_URL not set - printed only.")
    save_state(state)


if __name__ == "__main__":
    sys.exit(main())
