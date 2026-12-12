"""Daily OHLCV Data Loader & Point-in-Time Swing Feature Engine (100% Pure Python)."""

from __future__ import annotations

import io
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
CACHE_DAILY_DIR = BASE_DIR / "cache_daily"
NIFTY200_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TURNOVER_FLOOR_INR = 250_000_000.0

CORE_STARTER_POOL = (
    "YESBANK.NS",
    "OLAELEC.NS",
    "SUZLON.NS",
    "IDFCFIRSTB.NS",
    "IRFC.NS",
    "IDEA.NS",
)

FALLBACK_POOL = (
    "YESBANK.NS",
    "OLAELEC.NS",
    "SUZLON.NS",
    "IDFCFIRSTB.NS",
    "IRFC.NS",
    "IDEA.NS",
    "PNB.NS",
    "CANBK.NS",
    "BANKINDIA.NS",
    "MAHABANK.NS",
    "IOB.NS",
    "IDBI.NS",
    "NHPC.NS",
    "NTPCGREEN.NS",
    "SAIL.NS",
    "TATASTEEL.NS",
    "IOC.NS",
    "MOTHERSON.NS",
    "ASHOKLEY.NS",
    "GMRAIRPORT.NS",
    "ADANIPOWER.NS",
    "BAJAJHFL.NS",
    "IREDA.NS",
    "BHEL.NS",
    "NMDC.NS",
)


def fetch_candidate_pool() -> tuple[list[str], str]:
    """Fetch Nifty 200 constituents or fall back to 25 liquid NSE equities."""
    source = "FALLBACK_POOL"
    pool: list[str] = []
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(NIFTY200_URL, headers=headers, timeout=10)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if "Symbol" in df.columns and not df.empty:
            raw = [f"{str(s).strip()}.NS" for s in df["Symbol"].dropna().tolist() if str(s).strip()]
            if raw:
                pool = raw
                source = "NIFTY_200_LIVE"
    except Exception:
        pool = []

    if not pool:
        pool = list(FALLBACK_POOL)
        source = "FALLBACK_POOL"

    return sorted(set(pool) | set(CORE_STARTER_POOL)), source


def screen_top_daily_candidates(candidates: list[str], top_n: int = 25) -> list[str]:
    """Bulk-screen candidates on 10d daily bars and return Top N (₹10-₹200, >= ₹25 Cr turnover)."""
    bulk = yf.download(
        candidates,
        period="10d",
        interval="1d",
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if bulk is None or bulk.empty:
        return []

    scored: list[tuple[float, str]] = []
    for sym in candidates:
        try:
            df = bulk[sym].dropna(subset=["Close", "Volume"]) if isinstance(bulk.columns, pd.MultiIndex) else bulk.dropna(subset=["Close", "Volume"])
        except Exception:
            continue
        if df.empty or len(df) < 3:
            continue

        latest_close = float(df["Close"].iloc[-1])
        if not (10.0 <= latest_close <= 200.0):
            continue
        if float(df["Volume"].mean()) <= 0:
            continue
        avg_turnover = float((df["Close"] * df["Volume"]).mean())
        if avg_turnover < TURNOVER_FLOOR_INR:
            continue

        avg_range = float((((df["High"] - df["Low"]) / df["Close"]) * 100.0).mean())
        scored.append((avg_range * math.log1p(avg_turnover), sym))

    scored.sort(reverse=True)
    return [sym for _, sym in scored[:top_n]]


def download_daily_history(
    symbols: list[str],
    start: str = "2025-09-01",
    cache_dir: Path = CACHE_DAILY_DIR,
) -> dict[str, Any]:
    """Download daily OHLCV from `start` for `symbols` and ^NSEI (NIFTY50) into `cache_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    keep = set(symbols) | {"NIFTY50"}
    for stale in cache_dir.glob("*.csv"):
        if stale.stem not in keep:
            stale.unlink()

    cached_count = 0
    min_date: str | None = None
    max_date: str | None = None

    def _save_one(yf_ticker: str, out_name: str) -> tuple[str, str] | None:
        df = yf.download(
            yf_ticker,
            start=start,
            interval="1d",
            multi_level_index=False,
            progress=False,
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if any(col not in df.columns for col in REQUIRED_COLUMNS):
            return None
        df = df[REQUIRED_COLUMNS].dropna(subset=["Close"]).copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df.to_csv(cache_dir / f"{out_name}.csv")
        return df.index[0].strftime("%Y-%m-%d"), df.index[-1].strftime("%Y-%m-%d")

    for sym in symbols:
        try:
            span = _save_one(sym, sym)
            if span is not None:
                cached_count += 1
                min_date = span[0] if min_date is None or span[0] < min_date else min_date
                max_date = span[1] if max_date is None or span[1] > max_date else max_date
        except Exception:
            continue

    nifty_span = _save_one("^NSEI", "NIFTY50")
    return {
        "tickers_cached": cached_count,
        "min_date": min_date or "-",
        "max_date": max_date or "-",
        "nifty_span": nifty_span,
    }


def load_daily_cache(cache_dir: Path = CACHE_DAILY_DIR) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load all cached stock CSVs and NIFTY50.csv from `cache_dir`."""
    nifty_path = cache_dir / "NIFTY50.csv"
    if not nifty_path.exists():
        raise FileNotFoundError(f"Missing benchmark file: {nifty_path}")

    nifty_df = pd.read_csv(nifty_path, index_col=0, parse_dates=True).sort_index()
    symbol_dfs: dict[str, pd.DataFrame] = {}
    for csv_file in sorted(cache_dir.glob("*.csv")):
        if csv_file.stem == "NIFTY50":
            continue
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True).sort_index()
        if not df.empty:
            symbol_dfs[csv_file.stem] = df
    return symbol_dfs, nifty_df


def _compute_rsi_14(closes: pd.Series) -> float:
    if len(closes) < 15:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    last_loss = float(loss.iloc[-1])
    if last_loss == 0.0:
        return 100.0 if float(gain.iloc[-1]) > 0 else 50.0
    rs = float(gain.iloc[-1]) / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def _compute_atr_14_pct(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return 0.0
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    close = float(df["Close"].iloc[-1])
    return round((atr / close) * 100.0, 2) if close > 0 else 0.0


def compute_point_in_time_features(
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    as_of_date: date,
) -> dict[str, Any]:
    """Compute strictly point-in-time (date <= as_of_date) Nifty regime and per-stock swing brief."""
    nifty_sub = nifty_df[nifty_df.index.date <= as_of_date]
    if nifty_sub.empty:
        raise ValueError(f"No NIFTY50 data on or before {as_of_date}")

    n_closes = nifty_sub["Close"]
    n_close = round(float(n_closes.iloc[-1]), 2)
    n_ret_5d = (
        round(((n_closes.iloc[-1] / n_closes.iloc[-6]) - 1.0) * 100.0, 2)
        if len(n_closes) >= 6
        else 0.0
    )
    n_ret_20d = (
        round(((n_closes.iloc[-1] / n_closes.iloc[-21]) - 1.0) * 100.0, 2)
        if len(n_closes) >= 21
        else 0.0
    )
    n_ema20 = float(n_closes.ewm(span=20, adjust=False).mean().iloc[-1])
    n_ema50 = float(n_closes.ewm(span=50, adjust=False).mean().iloc[-1])
    n_above_20 = bool(n_closes.iloc[-1] > n_ema20)
    n_above_50 = bool(n_closes.iloc[-1] > n_ema50)

    if n_above_20 and n_above_50:
        regime_label = "BULLISH"
    elif not n_above_20 and not n_above_50:
        regime_label = "BEARISH"
    else:
        regime_label = "NEUTRAL"

    nifty_regime = {
        "as_of_date": as_of_date.isoformat(),
        "nifty_close": n_close,
        "nifty_ret_5d_pct": n_ret_5d,
        "nifty_ret_20d_pct": n_ret_20d,
        "nifty_above_20ema": n_above_20,
        "nifty_above_50ema": n_above_50,
        "regime_label": regime_label,
    }

    stocks: list[dict[str, Any]] = []
    for sym, df in sorted(symbol_dfs.items()):
        sub = df[df.index.date <= as_of_date]
        if sub.empty or sub.index[-1].date() != as_of_date:
            continue

        closes = sub["Close"]
        close = round(float(closes.iloc[-1]), 2)
        if close <= 0:
            continue

        ret_1d = (
            round(((closes.iloc[-1] / closes.iloc[-2]) - 1.0) * 100.0, 2)
            if len(closes) >= 2
            else 0.0
        )
        ret_5d = (
            round(((closes.iloc[-1] / closes.iloc[-6]) - 1.0) * 100.0, 2)
            if len(closes) >= 6
            else 0.0
        )
        ret_20d = (
            round(((closes.iloc[-1] / closes.iloc[-21]) - 1.0) * 100.0, 2)
            if len(closes) >= 21
            else 0.0
        )

        ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        dist_20ema = round(((closes.iloc[-1] - ema20) / ema20) * 100.0, 2) if ema20 > 0 else 0.0

        avg_vol_20 = float(sub["Volume"].tail(20).mean())
        vol_vs_20d = round(float(sub["Volume"].iloc[-1]) / avg_vol_20, 2) if avg_vol_20 > 0 else 0.0

        high_20d = float(sub["High"].tail(20).max())
        dist_20d_high = (
            round(((closes.iloc[-1] - high_20d) / high_20d) * 100.0, 2) if high_20d > 0 else 0.0
        )

        stocks.append(
            {
                "symbol": sym,
                "close": close,
                "max_qty_1000": int(1000.0 // close),
                "ret_1d_pct": ret_1d,
                "ret_5d_pct": ret_5d,
                "ret_20d_pct": ret_20d,
                "rel_strength_20d_vs_nifty_pct": round(ret_20d - n_ret_20d, 2),
                "rsi_14": _compute_rsi_14(closes),
                "dist_from_20ema_pct": dist_20ema,
                "above_20ema": bool(dist_20ema > 0),
                "above_50ema": bool(closes.iloc[-1] > ema50),
                "atr_14_pct": _compute_atr_14_pct(sub),
                "vol_vs_20d_avg": vol_vs_20d,
                "dist_from_20d_high_pct": dist_20d_high,
            }
        )

    return {"nifty_regime": nifty_regime, "stocks": stocks}


def filter_top5_swing_candidates(features: dict[str, Any]) -> list[dict[str, Any]]:
    """Return Top 5 above-50EMA candidates (RSI 35-72, <= ₹250) or [] when Nifty is BEARISH."""
    if features.get("nifty_regime", {}).get("regime_label") == "BEARISH":
        return []
    eligible = [
        s
        for s in features.get("stocks", [])
        if s.get("above_50ema") and 35.0 <= float(s.get("rsi_14", 0.0)) <= 72.0 and float(s.get("close", 999.0)) <= 250.0
    ]
    eligible.sort(key=lambda s: float(s.get("rel_strength_20d_vs_nifty_pct", 0.0)), reverse=True)
    return eligible[:5]


def main() -> None:
    """CLI entrypoint to download and cache Top 25 daily history + NIFTY50."""
    candidates, source = fetch_candidate_pool()
    top_25 = screen_top_daily_candidates(candidates, top_n=25)
    stats = download_daily_history(top_25, start="2025-09-01", cache_dir=CACHE_DAILY_DIR)
    print(f"Universe Source : {source} (screened {len(candidates)} -> Top {len(top_25)})")
    print(f"Tickers Cached  : {stats['tickers_cached']} in {CACHE_DAILY_DIR}")
    print(f"Stock Date Span : {stats['min_date']} -> {stats['max_date']}")
    print(f"NIFTY50 (^NSEI) : {stats['nifty_span']}")


if __name__ == "__main__":
    main()
