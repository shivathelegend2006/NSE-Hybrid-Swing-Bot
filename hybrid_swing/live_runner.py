"""Live V2_LOW_CHURN_RUNNER + Entry-Only NewsGuard + GitHub Pages Exporter."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import urllib.request
from dataclasses import asdict
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from hybrid_swing.agents import run_news_red_flag_check
from hybrid_swing.dashboard_export import DEFAULT_DASHBOARD_PATH, export_dashboard_data
from hybrid_swing.data_loader import (
    REQUIRED_COLUMNS,
    TURNOVER_FLOOR_INR,
    compute_point_in_time_features,
    fetch_candidate_pool,
)
from hybrid_swing.news_feed import fetch_live_headlines
from hybrid_swing.position_engine import ActiveSwingPosition, V2_CONFIG, evaluate_daily_bar
from paper_broker import IST, OrderRequest, PaperBroker, Position
from risk_guard import RiskGuard

BASE_DIR = Path(__file__).resolve().parent
LIVE_STATE_PATH = BASE_DIR / "hybrid_state.json"
LIVE_DB_PATH = BASE_DIR / "hybrid_ledger.db"


def send_ntfy_alert(title: str, message: str, dry_run: bool = False) -> None:
    """Send optional push notification via ntfy.sh ONLY on BUY/EXIT (no-op if unset/dry-run)."""
    topic = (os.getenv("NTFY_TOPIC") or "").strip()
    if dry_run or not topic:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}",
            data=message.encode("utf-8"),
            headers={"Title": title},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def fetch_live_daily_frames(
    min_close: float = V2_CONFIG["min_close"],
    max_close: float = V2_CONFIG["max_close"],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Fetch 6-month daily OHLCV directly in memory for Nifty 200 sub-₹160 stocks + ^NSEI."""
    candidates, _ = fetch_candidate_pool()
    bulk = yf.download(
        candidates + ["^NSEI"],
        period="6mo",
        interval="1d",
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if bulk is None or bulk.empty:
        raise RuntimeError("Failed to download 6-month daily frames from yfinance.")

    if isinstance(bulk.columns, pd.MultiIndex) and "^NSEI" in bulk.columns.get_level_values(0):
        nifty_df = bulk["^NSEI"][REQUIRED_COLUMNS].dropna(subset=["Close"]).copy()
    else:
        nifty_df = yf.download("^NSEI", period="6mo", interval="1d", multi_level_index=False, progress=False)
        nifty_df = nifty_df[REQUIRED_COLUMNS].dropna(subset=["Close"]).copy()

    nifty_df.index = pd.to_datetime(nifty_df.index).tz_localize(None)
    nifty_df = nifty_df.sort_index()

    symbol_dfs: dict[str, pd.DataFrame] = {}
    for sym in candidates:
        try:
            if not isinstance(bulk.columns, pd.MultiIndex) or sym not in bulk.columns.get_level_values(0):
                continue
            df = bulk[sym][REQUIRED_COLUMNS].dropna(subset=["Close", "Volume"]).copy()
            if len(df) < 30:
                continue
            latest_close = float(df["Close"].iloc[-1])
            if not (min_close <= latest_close <= max_close):
                continue
            avg_turnover = float((df["Close"] * df["Volume"]).tail(20).mean())
            if avg_turnover < TURNOVER_FLOOR_INR:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            symbol_dfs[sym] = df.sort_index()
        except Exception:
            continue

    return symbol_dfs, nifty_df


def filter_v2_candidates(features: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply V2_LOW_CHURN_RUNNER pure-math filter and rank by 20d relative strength."""
    if V2_CONFIG["require_nifty_above_20ema"] and not features["nifty_regime"]["nifty_above_20ema"]:
        return []

    eligible = [
        s
        for s in features.get("stocks", [])
        if s.get("above_50ema")
        and s.get("above_20ema", float(s.get("dist_from_20ema_pct", -1.0)) > 0.0)
        and V2_CONFIG["min_close"] <= float(s.get("close", 0.0)) <= V2_CONFIG["max_close"]
        and V2_CONFIG["min_rsi"] <= float(s.get("rsi_14", 0.0)) <= V2_CONFIG["max_rsi"]
        and int(s.get("max_qty_1000", 0)) >= 1
    ]
    eligible.sort(key=lambda s: float(s.get("rel_strength_20d_vs_nifty_pct", 0.0)), reverse=True)
    return eligible


def _save_state(
    state_path: Path,
    broker: PaperBroker,
    active_pos: ActiveSwingPosition | None,
    last_checked_date: str | None,
    cooldown_remaining: int,
    nifty_regime: dict[str, Any] | None = None,
    top_candidates: list[dict[str, Any]] | None = None,
    news_guard_log: dict[str, Any] | None = None,
) -> None:
    payload = {
        "available_cash": round(broker.available_cash, 2),
        "active_position": asdict(active_pos) if active_pos is not None else None,
        "last_checked_date": last_checked_date,
        "cooldown_remaining": cooldown_remaining,
        "nifty_regime": nifty_regime,
        "top_candidates": (top_candidates or [])[:3],
        "news_guard_log": news_guard_log,
    }
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_state(
    state_path: Path, broker: PaperBroker
) -> tuple[ActiveSwingPosition | None, str | None, int]:
    if not state_path.exists():
        return None, None, 0
    data = json.loads(state_path.read_text(encoding="utf-8"))
    broker.available_cash = float(data.get("available_cash", broker.starting_capital))
    pos_dict = data.get("active_position")
    active_pos = ActiveSwingPosition(**pos_dict) if isinstance(pos_dict, dict) else None
    if active_pos is not None:
        broker.open_positions[active_pos.symbol] = Position(
            symbol=active_pos.symbol,
            qty=active_pos.qty,
            entry_price=active_pos.entry_price,
            stop_loss=active_pos.current_stop,
            opened_at=datetime.fromisoformat(f"{active_pos.entry_date}T15:15:00+05:30"),
        )
    return active_pos, data.get("last_checked_date"), int(data.get("cooldown_remaining", 0))


def reset_live_state(
    capital: float = 1000.0,
    state_path: Path = LIVE_STATE_PATH,
    db_path: Path = LIVE_DB_PATH,
    dashboard_path: Path = DEFAULT_DASHBOARD_PATH,
) -> None:
    """Reset hybrid_state.json, hybrid_ledger.db, and dashboard_data.json cleanly."""
    if db_path.exists():
        db_path.unlink()
    broker = PaperBroker(starting_capital=capital, db_path=str(db_path))
    _save_state(state_path, broker, None, None, 0)
    broker.close()
    export_dashboard_data(
        state_path=state_path,
        db_path=db_path,
        out_path=dashboard_path,
        starting_capital=capital,
    )
    print(f"Reset complete: cash=₹{capital:.2f}, open_positions=0, ledger cleared.")


def run_cycle(
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    capital: float = 1000.0,
    dry_run: bool = False,
    no_news_veto: bool = False,
    state_path: Path = LIVE_STATE_PATH,
    db_path: Path = LIVE_DB_PATH,
    dashboard_path: Path = DEFAULT_DASHBOARD_PATH,
) -> dict[str, Any]:
    """Execute one V2_LOW_CHURN_RUNNER + Entry-Only NewsGuard daily cycle."""
    max_stock_date = max((df.index[-1].date() for df in symbol_dfs.values() if not df.empty), default=nifty_df.index[-1].date())
    latest_date = min(nifty_df.index[-1].date(), max_stock_date)
    broker = PaperBroker(starting_capital=capital, db_path=":memory:" if dry_run else str(db_path))
    guard = RiskGuard()
    active_pos, last_checked, cooldown = _load_state(state_path, broker)

    latest_prices = {sym: float(df["Close"].iloc[-1]) for sym, df in symbol_dfs.items() if not df.empty}
    feats = compute_point_in_time_features(symbol_dfs, nifty_df, latest_date)
    top3_math = filter_v2_candidates(feats)[:3]
    ng_log: dict[str, Any] | None = None

    print(
        f"Hybrid V2 Runner | Date: {latest_date.isoformat()} | Loaded {len(symbol_dfs)} stocks "
        f"| Last Checked: {last_checked} | Dry-Run: {dry_run}"
    )
    print(
        f"Nifty 50 Regime: {feats['nifty_regime']['regime_label']} "
        f"(Close={feats['nifty_regime']['nifty_close']}, Above20EMA={feats['nifty_regime']['nifty_above_20ema']})"
    )

    if not dry_run and last_checked == latest_date.isoformat():
        print("[SKIP] Latest trading day already evaluated.")
        export_dashboard_data(
            state_path=state_path,
            db_path=db_path,
            out_path=dashboard_path,
            market_date=latest_date.isoformat(),
            nifty_regime=feats["nifty_regime"],
            latest_prices=latest_prices,
            top_candidates=top3_math,
            starting_capital=capital,
        )
        broker.close()
        return {"status": "SKIPPED"}

    # 1. HOLDING: 100% pure Python V2 trailing stop (ZERO LLM calls).
    if active_pos is not None:
        df = symbol_dfs.get(active_pos.symbol)
        if df is not None and not df.empty:
            row = df.iloc[-1]
            latest_prices[active_pos.symbol] = float(row["Close"])
            bar = {
                "Open": float(row["Open"]),
                "High": float(row["High"]),
                "Low": float(row["Low"]),
                "Close": float(row["Close"]),
            }
            ev = evaluate_daily_bar(
                active_pos,
                bar,
                stage1_trigger_pct=V2_CONFIG["stage1_trigger_pct"],
                stage1_floor_pct=V2_CONFIG["stage1_floor_pct"],
                stage1_trail_pct=V2_CONFIG["stage1_trail_pct"],
                stage2_trail_pct=V2_CONFIG["stage2_trail_pct"],
            )
            if ev["action"] == "EXIT":
                trade = broker.close_position(
                    active_pos.symbol,
                    ltp=ev["price"],
                    timestamp=datetime.combine(latest_date, dt_time(15, 15), tzinfo=IST),
                    reason=ev["reason"],
                )
                msg = f"EXIT {active_pos.symbol} qty={trade.qty} @ ₹{trade.exit_price:.2f} | Net=₹{trade.net_pnl:.2f} ({ev['reason']})"
                print(f"[{msg}]")
                send_ntfy_alert("NSE Swing Bot EXIT", msg, dry_run=dry_run)
                active_pos = None
                cooldown = V2_CONFIG["entry_cooldown_days"]
            elif active_pos.days_held >= active_pos.max_hold_days:
                trade = broker.close_position(
                    active_pos.symbol,
                    ltp=bar["Close"],
                    timestamp=datetime.combine(latest_date, dt_time(15, 15), tzinfo=IST),
                    reason="MAX_HOLD_EXIT",
                )
                msg = f"EXIT {active_pos.symbol} qty={trade.qty} @ ₹{trade.exit_price:.2f} | Net=₹{trade.net_pnl:.2f} (MAX_HOLD_EXIT)"
                print(f"[{msg}]")
                send_ntfy_alert("NSE Swing Bot EXIT", msg, dry_run=dry_run)
                active_pos = None
                cooldown = V2_CONFIG["entry_cooldown_days"]
            else:
                print(
                    f"[HOLD] {active_pos.symbol} qty={active_pos.qty} LTP=₹{bar['Close']:.2f} "
                    f"Stop=₹{active_pos.current_stop:.2f} Stage={active_pos.stage} Days={active_pos.days_held}"
                )
    # 2. FLAT: Cooldown + Nifty Macro Shield + Top-3 V2 Candidates + Entry-Only NewsGuard.
    elif cooldown > 0:
        cooldown -= 1
        print(f"[COOLDOWN] Waiting ({cooldown} trading days remaining).")
    elif not top3_math:
        print(
            f"[CASH] No entry (NiftyAbove20EMA={feats['nifty_regime']['nifty_above_20ema']}, "
            "candidates=0)."
        )
    else:
        print("Top 3 Pure-Math Candidates:")
        for c in top3_math:
            print(
                f"  - {c['symbol']:<13} Close=₹{c['close']:.2f} RSI={c['rsi_14']:.1f} "
                f"RS20d={c['rel_strength_20d_vs_nifty_pct']:+.2f}% MaxQty={c['max_qty_1000']}"
            )

        for cand in top3_math:
            sym = cand["symbol"]
            if no_news_veto:
                status, reason, headlines = "CLEAR", "NewsGuard bypassed (--no-news-veto).", []
            else:
                headlines = fetch_live_headlines(sym, max_items=5)
                verdict, tel = run_news_red_flag_check(sym, headlines)
                status, reason = verdict.status, verdict.reason
                print(
                    f"NewsGuard ({sym}, {tel['model_name']}, {tel['key_slot']}): "
                    f"{status} — {reason}"
                )

            ng_log = {
                "symbol": sym,
                "status": status,
                "reason": reason,
                "headlines": [h["title"] for h in headlines[:3]],
                "checked_at": latest_date.isoformat(),
            }
            if status == "RED_FLAG":
                continue

            px = cand["close"]
            qty = int(broker.available_cash // (px * (1.0 + broker.slippage_pct)))
            if qty < 1:
                break
            sl = round(px * (1.0 - V2_CONFIG["stop_loss_pct"]), 2)
            order = OrderRequest(
                symbol=sym,
                side="BUY",
                qty=qty,
                ltp=px,
                stop_loss=sl,
                timestamp=datetime.combine(latest_date, dt_time(15, 15), tzinfo=IST),
            )
            if guard.check_entry(order, broker).allowed:
                pos = broker.open_position(order)
                active_pos = ActiveSwingPosition(
                    symbol=sym,
                    entry_date=latest_date.isoformat(),
                    entry_price=pos.entry_price,
                    qty=pos.qty,
                    thesis=f"V2_LOW_CHURN_RUNNER | {reason}",
                    initial_stop=pos.stop_loss,
                    current_stop=pos.stop_loss,
                    expected_target_pct=V2_CONFIG["stage2_trigger_pct"],
                    max_hold_days=V2_CONFIG["max_hold_days"],
                    highest_high=pos.entry_price,
                )
                msg = f"BUY {sym} qty={pos.qty} @ ₹{pos.entry_price:.2f} SL=₹{pos.stop_loss:.2f}"
                print(f"[ENTRY] {msg}")
                send_ntfy_alert("NSE Swing Bot BUY", msg, dry_run=dry_run)
                break

    summary = broker.get_summary(latest_prices=latest_prices)
    print(
        f"\nWallet Status: Cash=₹{summary['available_cash']:.2f} | "
        f"Holdings=₹{summary['open_positions_market_value']:.2f} | "
        f"Total Equity=₹{summary['total_equity']:.2f}"
    )

    if not dry_run:
        _save_state(
            state_path,
            broker,
            active_pos,
            latest_date.isoformat(),
            cooldown,
            nifty_regime=feats["nifty_regime"],
            top_candidates=top3_math,
            news_guard_log=ng_log,
        )
        export_dashboard_data(
            state_path=state_path,
            db_path=db_path,
            out_path=dashboard_path,
            market_date=latest_date.isoformat(),
            nifty_regime=feats["nifty_regime"],
            latest_prices=latest_prices,
            top_candidates=top3_math,
            news_guard_log=ng_log,
            starting_capital=capital,
        )

    broker.close()
    return {"status": "OK", "summary": summary, "active_position": active_pos, "news_guard_log": ng_log}


def main() -> None:
    """CLI entrypoint for V2_LOW_CHURN_RUNNER + Live NewsGuard."""
    parser = argparse.ArgumentParser(description="NSE Hybrid Swing V2 Live Runner")
    parser.add_argument("--mode", default="v2_pure_math", choices=["v2_pure_math"], help="Runner mode.")
    parser.add_argument("--capital", type=float, default=1000.0, help="Starting capital (INR).")
    parser.add_argument("--no-news-veto", action="store_true", help="Skip Gemini NewsGuard check.")
    parser.add_argument("--dry-run-once", action="store_true", help="Simulate without saving state.")
    parser.add_argument("--reset-state", action="store_true", help="Reset state, DB, and dashboard.")
    parser.add_argument("--export-dashboard", action="store_true", help="Export dashboard JSON only.")
    args = parser.parse_args()

    if args.reset_state:
        reset_live_state(capital=args.capital)
        return

    if args.export_dashboard:
        export_dashboard_data(starting_capital=args.capital)
        print(f"Exported dashboard JSON to {DEFAULT_DASHBOARD_PATH}")
        return

    symbol_dfs, nifty_df = fetch_live_daily_frames()
    run_cycle(
        symbol_dfs=symbol_dfs,
        nifty_df=nifty_df,
        capital=args.capital,
        dry_run=args.dry_run_once,
        no_news_veto=args.no_news_veto,
    )


if __name__ == "__main__":
    main()
