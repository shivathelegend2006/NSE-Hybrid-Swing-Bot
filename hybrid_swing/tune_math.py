"""Zero-Token Pure-Math 2-Year Stress Test & Capital Scaling Proof."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any

import pandas as pd

from hybrid_swing.data_loader import (
    CACHE_DAILY_DIR,
    compute_point_in_time_features,
    download_daily_history,
    load_daily_cache,
)
from hybrid_swing.position_engine import ActiveSwingPosition
from paper_broker import IST, OrderRequest, PaperBroker
from risk_guard import RiskGuard

BASE_DIR = Path(__file__).resolve().parent
CACHE_2YR_DIR = BASE_DIR / "cache_daily_2yr"


@dataclass(frozen=True)
class VariantConfig:
    """Configurable Pure-Math swing variant."""

    name: str
    max_close: float
    require_stock_20ema: bool
    min_rsi: float
    max_rsi: float
    min_vol_ratio: float
    min_atr_pct: float
    stop_loss_pct: float
    stage1_trigger_pct: float
    stage1_floor_pct: float
    stage1_trail_pct: float
    stage2_trigger_pct: float
    stage2_trail_pct: float
    max_hold_days: int
    cooldown_days: int


VARIANTS: tuple[VariantConfig, ...] = (
    VariantConfig(
        name="V0_BASELINE",
        max_close=250.0,
        require_stock_20ema=False,
        min_rsi=45.0,
        max_rsi=65.0,
        min_vol_ratio=0.0,
        min_atr_pct=0.0,
        stop_loss_pct=0.06,
        stage1_trigger_pct=0.06,
        stage1_floor_pct=0.015,
        stage1_trail_pct=0.035,
        stage2_trigger_pct=0.12,
        stage2_trail_pct=0.020,
        max_hold_days=22,
        cooldown_days=2,
    ),
    VariantConfig(
        name="V1_FULL_CASH",
        max_close=160.0,
        require_stock_20ema=True,
        min_rsi=45.0,
        max_rsi=68.0,
        min_vol_ratio=0.0,
        min_atr_pct=0.0,
        stop_loss_pct=0.06,
        stage1_trigger_pct=0.06,
        stage1_floor_pct=0.015,
        stage1_trail_pct=0.035,
        stage2_trigger_pct=0.12,
        stage2_trail_pct=0.020,
        max_hold_days=22,
        cooldown_days=2,
    ),
    VariantConfig(
        name="V2_LOW_CHURN_RUNNER",
        max_close=160.0,
        require_stock_20ema=True,
        min_rsi=45.0,
        max_rsi=68.0,
        min_vol_ratio=0.0,
        min_atr_pct=0.0,
        stop_loss_pct=0.075,
        stage1_trigger_pct=0.10,
        stage1_floor_pct=0.020,
        stage1_trail_pct=0.050,
        stage2_trigger_pct=0.20,
        stage2_trail_pct=0.030,
        max_hold_days=40,
        cooldown_days=3,
    ),
    VariantConfig(
        name="V3_CHASE_100_MO",
        max_close=160.0,
        require_stock_20ema=True,
        min_rsi=55.0,
        max_rsi=76.0,
        min_vol_ratio=1.25,
        min_atr_pct=2.2,
        stop_loss_pct=0.070,
        stage1_trigger_pct=0.08,
        stage1_floor_pct=0.015,
        stage1_trail_pct=0.040,
        stage2_trigger_pct=0.18,
        stage2_trail_pct=0.025,
        max_hold_days=35,
        cooldown_days=2,
    ),
)


def ensure_2yr_cache() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Ensure 2024-09-01 -> latest daily cache exists in cache_daily_2yr/."""
    if not (CACHE_2YR_DIR / "NIFTY50.csv").exists():
        tickers = sorted(
            p.stem for p in CACHE_DAILY_DIR.glob("*.csv") if p.stem != "NIFTY50"
        )
        print(f"Downloading 2-year daily history (2024-09-01 -> latest) for {len(tickers)} stocks...")
        download_daily_history(tickers, start="2024-09-01", cache_dir=CACHE_2YR_DIR)
    return load_daily_cache(CACHE_2YR_DIR)


def _evaluate_bar(pos: ActiveSwingPosition, bar: dict[str, float], cfg: VariantConfig) -> dict[str, Any]:
    pos.days_held += 1
    if bar["Low"] <= pos.current_stop:
        reason = "TRAIL_STAGE2" if pos.stage == 2 else ("TRAIL_STAGE1" if pos.stage == 1 else "STOP_LOSS")
        return {"action": "EXIT", "price": min(bar["Open"], pos.current_stop), "reason": reason}

    pos.highest_high = max(pos.highest_high, bar["High"])
    peak_gain = (pos.highest_high - pos.entry_price) / pos.entry_price
    floor = round(pos.entry_price * (1.0 + cfg.stage1_floor_pct), 2)

    if peak_gain >= cfg.stage2_trigger_pct:
        pos.stage = 2
        trail = round(pos.highest_high * (1.0 - cfg.stage2_trail_pct), 2)
        pos.current_stop = max(pos.current_stop, floor, trail)
    elif peak_gain >= cfg.stage1_trigger_pct:
        pos.stage = max(pos.stage, 1)
        trail = round(pos.highest_high * (1.0 - cfg.stage1_trail_pct), 2)
        pos.current_stop = max(pos.current_stop, floor, trail)

    if pos.days_held >= cfg.max_hold_days:
        return {"action": "EXIT", "price": bar["Close"], "reason": "MAX_HOLD_EXIT"}
    return {"action": "HOLD"}


def _run_nifty_period(nifty_df: pd.DataFrame, dates: list[date], capital: float) -> dict[str, Any]:
    closes = [float(nifty_df[nifty_df.index.date == d]["Close"].iloc[0]) for d in dates]
    first = closes[0]
    eqs = [capital * (c / first) for c in closes]
    peak = eqs[0]
    max_dd = 0.0
    for eq in eqs:
        peak = max(peak, eq)
        max_dd = min(max_dd, ((eq - peak) / peak) * 100.0)
    end_eq = round(eqs[-1], 2)
    net_pnl = round(end_eq - capital, 2)
    months = max(1, len({d.strftime("%Y-%m") for d in dates}))
    return {
        "name": "NIFTY50_BUY_HOLD",
        "end_equity": end_eq,
        "net_pnl": net_pnl,
        "net_pct": round((net_pnl / capital) * 100.0, 2),
        "gross_pnl": net_pnl,
        "charges": 0.0,
        "trades": 0,
        "win_pct": 100.0 if net_pnl > 0 else 0.0,
        "best": net_pnl,
        "worst": net_pnl,
        "max_dd_pct": round(max_dd, 2),
        "avg_per_month": round(net_pnl / months, 2),
    }


def run_variant_period(
    cfg: VariantConfig,
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    dates: list[date],
    capital: float = 1000.0,
) -> dict[str, Any]:
    """Run a single Pure-Math variant over `dates` at `capital`."""
    broker = PaperBroker(starting_capital=capital, db_path=":memory:")
    guard = RiskGuard()
    active_pos: ActiveSwingPosition | None = None
    latest_prices: dict[str, float] = {}
    cooldown = 0
    peak_eq = capital
    max_dd = 0.0

    for d in dates:
        for sym, df in symbol_dfs.items():
            sub = df[df.index.date <= d]
            if not sub.empty and sub.index[-1].date() == d:
                latest_prices[sym] = float(sub["Close"].iloc[-1])

        if active_pos is not None:
            sub = symbol_dfs[active_pos.symbol]
            sub = sub[sub.index.date <= d]
            if not sub.empty and sub.index[-1].date() == d:
                r = sub.iloc[-1]
                bar = {
                    "Open": float(r["Open"]),
                    "High": float(r["High"]),
                    "Low": float(r["Low"]),
                    "Close": float(r["Close"]),
                }
                ev = _evaluate_bar(active_pos, bar, cfg)
                if ev["action"] == "EXIT":
                    broker.close_position(
                        active_pos.symbol,
                        ltp=ev["price"],
                        timestamp=datetime.combine(d, dt_time(15, 15), tzinfo=IST),
                        reason=ev["reason"],
                    )
                    active_pos = None
                    cooldown = cfg.cooldown_days
        elif cooldown > 0:
            cooldown -= 1
        else:
            feats = compute_point_in_time_features(symbol_dfs, nifty_df, d)
            if feats["nifty_regime"]["nifty_above_20ema"]:
                eligible = [
                    s
                    for s in feats["stocks"]
                    if s["above_50ema"]
                    and (not cfg.require_stock_20ema or s["dist_from_20ema_pct"] > 0)
                    and s["close"] <= cfg.max_close
                    and cfg.min_rsi <= s["rsi_14"] <= cfg.max_rsi
                    and s["vol_vs_20d_avg"] >= cfg.min_vol_ratio
                    and s["atr_14_pct"] >= cfg.min_atr_pct
                ]
                if eligible:
                    eligible.sort(key=lambda s: s["rel_strength_20d_vs_nifty_pct"], reverse=True)
                    pick = eligible[0]
                    px = pick["close"]
                    qty = int(broker.available_cash // (px * (1.0 + broker.slippage_pct)))
                    if qty >= 1:
                        sl = round(px * (1.0 - cfg.stop_loss_pct), 2)
                        order = OrderRequest(
                            symbol=pick["symbol"],
                            side="BUY",
                            qty=qty,
                            ltp=px,
                            stop_loss=sl,
                            timestamp=datetime.combine(d, dt_time(15, 15), tzinfo=IST),
                        )
                        if guard.check_entry(order, broker).allowed:
                            pos = broker.open_position(order)
                            active_pos = ActiveSwingPosition(
                                symbol=pick["symbol"],
                                entry_date=d.isoformat(),
                                entry_price=pos.entry_price,
                                qty=pos.qty,
                                thesis=cfg.name,
                                initial_stop=pos.stop_loss,
                                current_stop=pos.stop_loss,
                                expected_target_pct=cfg.stage2_trigger_pct,
                                max_hold_days=cfg.max_hold_days,
                                highest_high=pos.entry_price,
                            )

        eq_now = broker.get_summary(latest_prices=latest_prices)["total_equity"]
        peak_eq = max(peak_eq, eq_now)
        max_dd = min(max_dd, ((eq_now - peak_eq) / peak_eq) * 100.0)

    summary = broker.get_summary(latest_prices=latest_prices)
    wins = sum(1 for t in broker.closed_trades if t.net_pnl > 0)
    n_trades = summary["total_trades"]
    net_total = round(summary["total_equity"] - capital, 2)
    months = max(1, len({d.strftime("%Y-%m") for d in dates}))
    best = round(max((t.net_pnl for t in broker.closed_trades), default=0.0), 2)
    worst = round(min((t.net_pnl for t in broker.closed_trades), default=0.0), 2)
    broker.close()

    return {
        "name": cfg.name,
        "end_equity": round(summary["total_equity"], 2),
        "net_pnl": net_total,
        "net_pct": round((net_total / capital) * 100.0, 2),
        "gross_pnl": round(summary["gross_pnl"], 2),
        "charges": round(summary["total_charges"], 2),
        "trades": n_trades,
        "win_pct": round((wins / n_trades) * 100.0, 1) if n_trades else 0.0,
        "best": best,
        "worst": worst,
        "max_dd_pct": round(max_dd, 2),
        "avg_per_month": round(net_total / months, 2),
    }


def _print_comparison_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n{title}")
    print("=" * 118)
    print(
        f"{'Variant':<21} {'End Eq':>9} {'Net P&L':>9} {'Net %':>8} {'Gross':>9} {'Charges':>8} "
        f"{'Trd':>4} {'Win%':>6} {'Best':>8} {'Worst':>8} {'MaxDD%':>7} {'Avg₹/Mo':>8}"
    )
    print("-" * 118)
    for r in rows:
        print(
            f"{r['name']:<21} {r['end_equity']:>9.2f} {r['net_pnl']:>9.2f} {r['net_pct']:>+7.2f}% "
            f"{r['gross_pnl']:>9.2f} {r['charges']:>8.2f} {r['trades']:>4} {r['win_pct']:>5.1f}% "
            f"{r['best']:>8.2f} {r['worst']:>8.2f} {r['max_dd_pct']:>6.2f}% {r['avg_per_month']:>8.2f}"
        )
    print("=" * 118)


def main() -> None:
    """Run 2026 & 2025 out-of-sample stress test plus 2026 capital scaling proof."""
    symbol_dfs, nifty_df = ensure_2yr_cache()
    all_dates = sorted(d for d in nifty_df.index.date)
    dates_2025 = [d for d in all_dates if d.year == 2025]
    dates_2026 = [d for d in all_dates if d.year == 2026]

    rows_2026 = [_run_nifty_period(nifty_df, dates_2026, 1000.0)]
    rows_2025 = [_run_nifty_period(nifty_df, dates_2025, 1000.0)]
    for cfg in VARIANTS:
        rows_2026.append(run_variant_period(cfg, symbol_dfs, nifty_df, dates_2026, 1000.0))
        rows_2025.append(run_variant_period(cfg, symbol_dfs, nifty_df, dates_2025, 1000.0))

    _print_comparison_table(
        f"Table 1 — 2026 Full-Year Comparison (₹1,000 Capital | {dates_2026[0]} to {dates_2026[-1]})",
        rows_2026,
    )
    _print_comparison_table(
        f"Table 2 — 2025 Out-of-Sample Reality Check (₹1,000 Capital | {dates_2025[0]} to {dates_2025[-1]})",
        rows_2025,
    )

    # Pick top-performing 2-year variant (by sum of 2025 + 2026 Net %).
    combined_scores = {
        cfg.name: rows_2025[i + 1]["net_pct"] + rows_2026[i + 1]["net_pct"]
        for i, cfg in enumerate(VARIANTS)
    }
    winner_name = max(combined_scores, key=lambda k: combined_scores[k])
    winner_cfg = next(c for c in VARIANTS if c.name == winner_name)

    print(f"\nTable 3 — Capital Scaling Proof (2026, Winning 2-Yr Variant: {winner_name})")
    print("=" * 84)
    print(f"{'Capital':>10} {'Gross %':>10} {'Charges (% Cap)':>16} {'Net %':>10} {'Net P&L (₹)':>13} {'Avg ₹/Mo':>10}")
    print("-" * 84)
    for cap in (1000.0, 5000.0, 10000.0):
        res = run_variant_period(winner_cfg, symbol_dfs, nifty_df, dates_2026, cap)
        gross_pct = (res["gross_pnl"] / cap) * 100.0
        chg_pct = (res["charges"] / cap) * 100.0
        print(
            f"₹{cap:>9.0f} {gross_pct:>+9.2f}% {chg_pct:>15.2f}% {res['net_pct']:>+9.2f}% "
            f"{res['net_pnl']:>13.2f} {res['avg_per_month']:>10.2f}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()
