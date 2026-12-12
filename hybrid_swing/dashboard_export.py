"""Dashboard JSON Exporter for GitHub Pages (100% Pure Python, Zero LLM imports)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from hybrid_swing.position_engine import ActiveSwingPosition
from paper_broker import IST, calculate_equity_charges

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DEFAULT_STATE_PATH = BASE_DIR / "hybrid_state.json"
DEFAULT_DB_PATH = BASE_DIR / "hybrid_ledger.db"
DEFAULT_DASHBOARD_PATH = ROOT_DIR / "docs" / "dashboard_data.json"


def compute_square_off_now(
    pos: ActiveSwingPosition,
    ltp: float,
    slippage_pct: float = 0.0005,
) -> dict[str, Any]:
    """Compute exact net profit and breakeven sell price for an immediate Delivery exit."""
    buy_val = pos.entry_price * pos.qty
    exit_fill = ltp * (1.0 - slippage_pct)
    sell_val = exit_fill * pos.qty

    cb = calculate_equity_charges(buy_value=buy_val, sell_value=sell_val, is_delivery=True)
    gross_pnl = (exit_fill - pos.entry_price) * pos.qty
    est_exit_slippage = (ltp - exit_fill) * pos.qty
    net_profit = gross_pnl - cb.total_charges
    net_pct = (net_profit / buy_val) * 100.0 if buy_val > 0 else 0.0

    # Binary search for exact LTP where net_profit >= 0 after slippage + Delivery charges.
    lo = pos.entry_price * 0.90
    hi = pos.entry_price * 1.50
    for _ in range(45):
        mid = (lo + hi) / 2.0
        m_fill = mid * (1.0 - slippage_pct)
        m_sell = m_fill * pos.qty
        m_cb = calculate_equity_charges(buy_value=buy_val, sell_value=m_sell, is_delivery=True)
        m_net = ((m_fill - pos.entry_price) * pos.qty) - m_cb.total_charges
        if m_net >= 0.0:
            hi = mid
        else:
            lo = mid
    breakeven_px = round(hi, 2)

    return {
        "symbol": pos.symbol,
        "qty": pos.qty,
        "entry_price": round(pos.entry_price, 2),
        "entry_date": pos.entry_date,
        "days_held": pos.days_held,
        "ltp": round(ltp, 2),
        "highest_high": round(pos.highest_high, 2),
        "current_stop": round(pos.current_stop, 2),
        "stage": pos.stage,
        "stage1_trigger_price": round(pos.entry_price * 1.10, 2),
        "stage2_trigger_price": round(pos.entry_price * 1.20, 2),
        "invested_cost": round(buy_val, 2),
        "gross_value_now": round(sell_val, 2),
        "gross_pnl": round(gross_pnl, 2),
        "est_exit_slippage": round(est_exit_slippage, 2),
        "est_delivery_charges": round(cb.total_charges, 2),
        "net_profit_if_squared_off": round(net_profit, 2),
        "net_return_pct_if_squared_off": round(net_pct, 2),
        "breakeven_sell_price": breakeven_px,
    }


def _read_closed_trades(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    try:
        has_tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='trades'"
        ).fetchone()
        if not has_tbl:
            return []
        rows = conn.execute(
            """
            SELECT symbol, trade_type, qty, entry_price, exit_price,
                   opened_at, closed_at, gross_pnl, charges, slippage_cost,
                   net_pnl, exit_reason
            FROM trades
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "symbol": r[0],
            "trade_type": r[1],
            "qty": r[2],
            "entry_price": round(float(r[3]), 2),
            "exit_price": round(float(r[4]), 2),
            "entry_date": str(r[5])[:10],
            "exit_date": str(r[6])[:10],
            "gross_pnl": round(float(r[7]), 2),
            "charges": round(float(r[8]), 2),
            "slippage_cost": round(float(r[9]), 2),
            "net_pnl": round(float(r[10]), 2),
            "exit_reason": r[11],
        }
        for r in rows
    ]


def export_dashboard_data(
    state_path: Path = DEFAULT_STATE_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    out_path: Path = DEFAULT_DASHBOARD_PATH,
    market_date: str | None = None,
    nifty_regime: dict[str, Any] | None = None,
    latest_prices: dict[str, float] | None = None,
    top_candidates: list[dict[str, Any]] | None = None,
    news_guard_log: dict[str, Any] | None = None,
    starting_capital: float = 1000.0,
) -> dict[str, Any]:
    """Build and write `docs/dashboard_data.json` from state, SQLite ledger, and snapshot."""
    state_data: dict[str, Any] = {}
    if state_path.exists():
        try:
            state_data = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state_data = {}

    cash = float(state_data.get("available_cash", starting_capital))
    pos_dict = state_data.get("active_position")
    active_pos = ActiveSwingPosition(**pos_dict) if isinstance(pos_dict, dict) else None
    prices = latest_prices or {}

    closed_trades = _read_closed_trades(db_path)
    square_off_now: dict[str, Any] | None = None
    holdings_value = 0.0

    if active_pos is not None:
        ltp = float(prices.get(active_pos.symbol, active_pos.entry_price))
        holdings_value = round(ltp * active_pos.qty, 2)
        square_off_now = compute_square_off_now(active_pos, ltp=ltp)

    total_equity = round(cash + holdings_value, 2)
    total_net_pnl = round(total_equity - starting_capital, 2)
    total_return_pct = round((total_net_pnl / starting_capital) * 100.0, 2) if starting_capital > 0 else 0.0

    equity_curve: list[dict[str, Any]] = [{"date": "Start", "equity": round(starting_capital, 2)}]
    running = starting_capital
    for tr in closed_trades:
        running = round(running + tr["net_pnl"], 2)
        equity_curve.append({"date": tr["exit_date"], "equity": running})
    m_date = market_date or state_data.get("last_checked_date") or datetime.now(IST).strftime("%Y-%m-%d")
    if equity_curve[-1]["date"] != m_date or equity_curve[-1]["equity"] != total_equity:
        equity_curve.append({"date": m_date, "equity": total_equity})

    regime = nifty_regime or state_data.get("nifty_regime") or {
        "nifty_close": 0.0,
        "nifty_above_20ema": False,
        "regime_label": "UNKNOWN",
    }
    candidates = top_candidates if top_candidates is not None else state_data.get("top_candidates", [])
    ng_log = news_guard_log if news_guard_log is not None else state_data.get("news_guard_log")

    payload = {
        "updated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "market_date": m_date,
        "nifty_regime": {
            "close": regime.get("nifty_close", 0.0),
            "above_20ema": regime.get("nifty_above_20ema", False),
            "label": regime.get("regime_label", "UNKNOWN"),
        },
        "wallet": {
            "starting_capital": round(starting_capital, 2),
            "cash": round(cash, 2),
            "holdings_value": holdings_value,
            "total_equity": total_equity,
            "total_net_pnl": total_net_pnl,
            "total_return_pct": total_return_pct,
        },
        "square_off_now": square_off_now,
        "equity_curve": equity_curve,
        "top_candidates": candidates[:3],
        "news_guard_log": ng_log,
        "closed_trades": closed_trades,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
