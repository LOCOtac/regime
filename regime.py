"""
regime_model.py
A simple, practical "regime model" you can run today for 3–5 day trading.

What it does:
- Pulls daily OHLCV prices (Yahoo Finance by default)
- Computes features: trend, momentum (RSI), volatility, structure (distance vs MA)
- Classifies regime: BULLISH / BEARISH / NEUTRAL / HIGH_VOL
- Outputs a 3–5 day "trade filter" recommendation (Long only / Short only / Small size / Skip)

Usage:
  python regime_model.py --symbol NVDA --lookback 252
  python regime_model.py --symbol TSLA --source yahoo

Optional:
  export FMP_API_KEY="..." and use --source fmp
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional, Literal, Dict

import numpy as np
import pandas as pd

# -------------------------
# Data loaders
# -------------------------

def fetch_prices_yahoo(symbol: str, lookback: int = 400) -> pd.DataFrame:
    """
    Yahoo Finance loader via yfinance.
    pip install yfinance
    """
    try:
        import yfinance as yf
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: yfinance\n"
            "Install with: pip install yfinance"
        ) from e

    # pull a bit extra to cover indicator warmup
    period_days = max(lookback + 100, 300)

    df = yf.download(symbol, period=f"{period_days}d", interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError(f"No data returned from Yahoo for {symbol}")

    # Standardize column names
    df = df.rename(columns={
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "AdjClose",
        "Volume": "Volume",
    })

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df.tail(lookback)


def fetch_prices_fmp(symbol: str, api_key: Optional[str] = None, lookback: int = 400) -> pd.DataFrame:
    """
    FMP stable endpoint loader (EOD full).
    pip install requests
    """
    import requests

    api_key = api_key or os.getenv("FMP_API_KEY")
    if not api_key:
        raise ValueError("Missing FMP_API_KEY. Set it: export FMP_API_KEY='YOUR_KEY'")

    url = (
        "https://financialmodelingprep.com/stable/historical-price-eod/full"
        f"?symbol={symbol}&apikey={api_key}"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()

    # Supports either {"symbol": "...", "historical":[...]} or list directly
    if isinstance(data, dict) and "historical" in data:
        rows = data["historical"]
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError("Unexpected FMP response shape")

    df = pd.DataFrame(rows)
    # Common fields: date, open, high, low, close, volume
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df.rename(columns={
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    })
    df = df.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].copy()
    return df.tail(lookback)


# -------------------------
# Indicators / features
# -------------------------

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = (-delta).clip(lower=0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(alpha=1/period, adjust=False).mean()


def zscore(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


# -------------------------
# Regime output
# -------------------------

Regime = Literal["BULLISH", "BEARISH", "NEUTRAL", "HIGH_VOL"]

@dataclass
class RegimeResult:
    symbol: str
    regime: Regime
    confidence: float
    trade_filter_3_5d: str
    risk_multiplier: float
    features: Dict[str, float]


def classify_regime(df: pd.DataFrame) -> RegimeResult:
    """
    Rule-based regime classifier (simple + effective).
    You can replace this later with GMM/HMM, but this gets you started immediately.
    """
    symbol = getattr(df, "symbol", "UNKNOWN")

    close = df["Close"].astype(float)

    # Core features
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    ema20 = ema(close, 20)
    rsi14 = rsi(close, 14)
    atr14 = atr(df, 14)
    ret1 = close.pct_change()
    vol20 = ret1.rolling(20).std(ddof=0)  # daily volatility proxy

    # Latest point
    c = float(close.iloc[-1])
    ma20_last = float(ma20.iloc[-1])
    ma50_last = float(ma50.iloc[-1])
    ema20_last = float(ema20.iloc[-1])
    rsi_last = float(rsi14.iloc[-1])
    atr_last = float(atr14.iloc[-1])
    vol_last = float(vol20.iloc[-1])

    # Trend strength: slope of MA20 over 10 days
    ma20_slope = float((ma20.iloc[-1] - ma20.iloc[-11]) / (10 * ma20.iloc[-11])) if len(ma20) >= 11 else 0.0

    # Structure: distance vs MA20/MA50
    dist_ma20 = (c - ma20_last) / ma20_last if ma20_last else 0.0
    dist_ma50 = (c - ma50_last) / ma50_last if ma50_last else 0.0

    # Volatility regime relative to recent history
    vol_z = float(zscore(vol20, window=60).iloc[-1]) if len(vol20) >= 60 else 0.0

    # --- Scoring ---
    bull_score = 0
    bear_score = 0
    neutral_score = 0
    highvol_score = 0

    # Trend
    if c > ma20_last and ma20_last > ma50_last and ma20_slope > 0:
        bull_score += 3
    if c < ma20_last and ma20_last < ma50_last and ma20_slope < 0:
        bear_score += 3

    # Momentum
    if rsi_last >= 55:
        bull_score += 2
    elif rsi_last <= 45:
        bear_score += 2
    else:
        neutral_score += 1

    # Structure / positioning
    if dist_ma20 > 0.01:
        bull_score += 1
    if dist_ma20 < -0.01:
        bear_score += 1

    # Volatility
    if vol_z >= 1.0:
        highvol_score += 3
    if vol_z <= -0.5:
        # calm
        bull_score += 0.5
        bear_score += 0.5

    # Decide regime
    scores = {
        "BULLISH": bull_score,
        "BEARISH": bear_score,
        "NEUTRAL": neutral_score,
        "HIGH_VOL": highvol_score,
    }
    regime = max(scores, key=scores.get)  # type: ignore

    # Confidence as softmax-ish on top-2 gap
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top, second = sorted_scores[0], sorted_scores[1]
    gap = float(top[1] - second[1])
    confidence = float(1 / (1 + np.exp(-gap)))  # sigmoid of gap -> (0.5..~1)

    # Translate to 3–5 day trade filter + risk
    if regime == "BULLISH":
        trade_filter = "Long-only (3–5d). Prefer pullbacks/breakouts with tight invalidation."
        risk_mult = 1.0 if confidence >= 0.75 else 0.7
    elif regime == "BEARISH":
        trade_filter = "Short-only or stay out (3–5d). If long, reduce size heavily and use tight stops."
        risk_mult = 0.8 if confidence >= 0.75 else 0.5
    elif regime == "HIGH_VOL":
        trade_filter = "High-vol regime: smaller size, faster exits, or skip unless you have a strong catalyst."
        risk_mult = 0.5
    else:
        trade_filter = "Neutral regime: trade smaller or wait. Prefer mean-reversion/range plays."
        risk_mult = 0.6

    # Package features (latest)
    feats = {
        "close": c,
        "ma20": ma20_last,
        "ma50": ma50_last,
        "ma20_slope": ma20_slope,
        "rsi14": rsi_last,
        "atr14": atr_last,
        "vol20": vol_last,
        "vol_z60": vol_z,
        "dist_ma20": dist_ma20,
        "dist_ma50": dist_ma50,
        "scores_bull": float(bull_score),
        "scores_bear": float(bear_score),
        "scores_neutral": float(neutral_score),
        "scores_highvol": float(highvol_score),
    }

    return RegimeResult(
        symbol=symbol,
        regime=regime,  # type: ignore
        confidence=confidence,
        trade_filter_3_5d=trade_filter,
        risk_multiplier=risk_mult,
        features=feats,
    )


def pretty_print(res: RegimeResult) -> None:
    print("\n==============================")
    print(f"Regime Report: {res.symbol}")
    print("==============================")
    print(f"Regime:        {res.regime}")
    print(f"Confidence:    {res.confidence:.2f}")
    print(f"Risk Mult:     {res.risk_multiplier:.2f}")
    print(f"3–5d Filter:   {res.trade_filter_3_5d}")
    print("------------------------------")
    keys = [
        "close", "ma20", "ma50", "ma20_slope", "rsi14",
        "vol20", "vol_z60", "atr14", "dist_ma20", "dist_ma50"
    ]
    for k in keys:
        v = res.features.get(k, None)
        if v is None:
            continue
        if "dist_" in k or "slope" in k or "vol" in k:
            print(f"{k:12s}: {v: .4f}")
        else:
            print(f"{k:12s}: {v: .2f}")
    print("==============================\n")


# -------------------------
# CLI
# -------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", required=True, help="Ticker symbol, e.g., NVDA")
    p.add_argument("--source", default="yahoo", choices=["yahoo", "fmp"], help="Data source")
    p.add_argument("--lookback", type=int, default=252, help="Trading days to use")
    args = p.parse_args()

    symbol = args.symbol.upper()

    if args.source == "yahoo":
        df = fetch_prices_yahoo(symbol, lookback=args.lookback)
    else:
        df = fetch_prices_fmp(symbol, lookback=args.lookback)

    # attach symbol for printing
    df.symbol = symbol  # type: ignore

    res = classify_regime(df)
    pretty_print(res)


if __name__ == "__main__":
    main()
