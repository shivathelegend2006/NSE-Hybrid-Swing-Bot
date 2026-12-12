"""Full YTD 2026 Daily Swing Arena: NIFTY50 Buy&Hold vs HYBRID_PURE_MATH vs HYBRID_EVENT_AGENT."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any

import pandas as pd

from hybrid_swing.agents import (
    DEFAULT_CACHE_PATH,
    EntryScoutContext,
    MonitorContext,
    MonitorDecision,
    SwingEntryPlan,
    _load_cache,
    run_entry_scout,
    run_event_monitor,
)
from hybrid_swing.data_loader import (
    CACHE_DAILY_DIR,
    compute_point_in_time_features,
    filter_top5_swing_candidates,
    load_daily_cache,
)
from hybrid_swing.position_engine import ActiveSwingPosition, evaluate_daily_bar
from paper_broker import IST, OrderRequest, PaperBroker, calculate_equity_charges
from risk_guard import RiskGuard

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT_PATH = BASE_DIR / "hybrid_2026_report.json"


def _as_ist_dt(d: date) -> datetime:
    return datetime.combine(d, dt_time(15, 15), tzinfo=IST)


def _get_bar_dict(df: pd.DataFrame, d: date) -> dict[str, float] | None:
    sub = df[df.index.date <= d]
    if sub.empty or sub.index[-1].date() != d:
        return None
    row = sub.iloc[-1]
    prev_close = float(sub["Close"].iloc[-2]) if len(sub) >= 2 else float(row["Open"])
    return {
        "Open": float(row["Open"]),
        "High": float(row["High"]),
        "Low": float(row["Low"]),
        "Close": float(row["Close"]),
        "Volume": float(row["Volume"]),
        "PrevClose": prev_close,
    }


def _get_recent_bars(df: pd.DataFrame, d: date, limit: int = 5) -> list[dict[str, Any]]:
    sub = df[df.index.date <= d].tail(limit)
    return [
        {
            "date": ts.strftime("%Y-%m-%d"),
            "open": round(float(r["Open"]), 2),
            "high": round(float(r["High"]), 2),
            "low": round(float(r["Low"]), 2),
            "close": round(float(r["Close"]), 2),
        }
        for ts, r in sub.iterrows()
    ]


def _run_nifty_buy_hold(
    nifty_df: pd.DataFrame, test_dates: list[date], capital: float
) -> dict[str, Any]:
    first_close = float(nifty_df[nifty_df.index.date == test_dates[0]]["Close"].iloc[0])
    last_close = float(nifty_df[nifty_df.index.date == test_dates[-1]]["Close"].iloc[0])
    end_eq = round(capital * (last_close / first_close), 2)
    net_pnl = round(end_eq - capital, 2)
    ret_pct = round(((end_eq - capital) / capital) * 100.0, 2)
    return {
        "lane": "NIFTY50_BUY_HOLD",
        "summary": {
            "starting_capital": capital,
            "available_cash": 0.0,
            "open_positions_market_value": end_eq,
            "total_equity": end_eq,
            "total_trades": 0,
            "intraday_trades": 0,
            "delivery_trades": 0,
            "gross_pnl": net_pnl,
            "total_charges": 0.0,
            "total_slippage": 0.0,
            "net_pnl": 0.0,
        },
        "avg_hold_days": len(test_dates),
        "win_rate_pct": 100.0 if net_pnl > 0 else 0.0,
        "avg_win": net_pnl if net_pnl > 0 else 0.0,
        "avg_loss": net_pnl if net_pnl <= 0 else 0.0,
        "best_trade": net_pnl,
        "worst_trade": net_pnl,
        "unrealized_pnl": net_pnl,
        "net_return_pct": ret_pct,
        "charge_split": {"brokerage": 0.0, "taxes_and_gst": 0.0, "slippage": 0.0},
        "trades": [],
        "open_positions": [],
        "monthly_breakdown": [],
        "agent_logs": [],
        "telemetry": {
            "entry_calls": 0,
            "monitor_calls": 0,
            "requests": 0,
            "total_tokens": 0,
            "est_paid_usd": 0.0,
            "models_used": [],
            "fallback_triggers": 0,
        },
    }


def _run_pure_math_lane(
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    test_dates: list[date],
    capital: float,
    cooldown_days: int,
) -> dict[str, Any]:
    broker = PaperBroker(starting_capital=capital, db_path=":memory:")
    guard = RiskGuard()
    active_pos: ActiveSwingPosition | None = None
    hold_days_list: list[int] = []
    latest_prices: dict[str, float] = {}
    cooldown = 0

    for d in test_dates:
        for sym, df in symbol_dfs.items():
            b = _get_bar_dict(df, d)
            if b is not None:
                latest_prices[sym] = b["Close"]

        if active_pos is not None:
            bar = _get_bar_dict(symbol_dfs[active_pos.symbol], d)
            if bar is not None:
                ev = evaluate_daily_bar(active_pos, bar)
                if ev["action"] == "EXIT":
                    broker.close_position(
                        active_pos.symbol,
                        ltp=ev["price"],
                        timestamp=_as_ist_dt(d),
                        reason=ev["reason"],
                    )
                    hold_days_list.append(active_pos.days_held)
                    active_pos = None
                    cooldown = cooldown_days
                elif ev["action"] == "WAKE_MONITOR" and ev["wake_reason"] == "MAX_HOLD_REVIEW":
                    broker.close_position(
                        active_pos.symbol,
                        ltp=bar["Close"],
                        timestamp=_as_ist_dt(d),
                        reason="MAX_HOLD_EXIT",
                    )
                    hold_days_list.append(active_pos.days_held)
                    active_pos = None
                    cooldown = cooldown_days
            continue

        if cooldown > 0:
            cooldown -= 1
            continue

        feats = compute_point_in_time_features(symbol_dfs, nifty_df, d)
        if not feats["nifty_regime"]["nifty_above_20ema"]:
            continue

        eligible = [
            s
            for s in feats["stocks"]
            if s["above_50ema"] and 45.0 <= s["rsi_14"] <= 65.0 and s["max_qty_1000"] >= 1
        ]
        if not eligible:
            continue
        eligible.sort(key=lambda s: s["rel_strength_20d_vs_nifty_pct"], reverse=True)
        pick = eligible[0]
        px = pick["close"]
        qty = int(broker.available_cash // (px * (1.0 + broker.slippage_pct)))
        if qty < 1:
            continue
        sl = round(px * (1.0 - 0.06), 2)
        order = OrderRequest(
            symbol=pick["symbol"],
            side="BUY",
            qty=qty,
            ltp=px,
            stop_loss=sl,
            timestamp=_as_ist_dt(d),
        )
        if guard.check_entry(order, broker).allowed:
            pos = broker.open_position(order)
            active_pos = ActiveSwingPosition(
                symbol=pick["symbol"],
                entry_date=d.isoformat(),
                entry_price=pos.entry_price,
                qty=pos.qty,
                thesis="Pure-math RS leader above 50EMA with RSI 45-65.",
                initial_stop=pos.stop_loss,
                current_stop=pos.stop_loss,
                expected_target_pct=0.12,
                max_hold_days=22,
                highest_high=pos.entry_price,
            )

    res = _package_lane("HYBRID_PURE_MATH", broker, latest_prices, hold_days_list, test_dates, [], {})
    broker.close()
    return res


def _mock_scout(ctx: EntryScoutContext) -> tuple[SwingEntryPlan, dict[str, Any]]:
    regime = ctx.features["nifty_regime"]
    stocks = ctx.features["stocks"]
    eligible = [
        s for s in stocks if s["above_50ema"] and 42.0 <= s["rsi_14"] <= 62.0 and s["max_qty_1000"] >= 1
    ]
    if regime["regime_label"] == "BEARISH" or not eligible:
        plan = SwingEntryPlan(
            action="WAIT_IN_CASH",
            symbol=None,
            conviction=40,
            thesis=f"Offline mock waiting in cash (regime={regime['regime_label']}).",
        )
    else:
        eligible.sort(key=lambda s: s["rel_strength_20d_vs_nifty_pct"], reverse=True)
        top = eligible[0]
        plan = SwingEntryPlan(
            action="BUY",
            symbol=top["symbol"],
            conviction=80,
            initial_stop_loss_pct=0.06,
            expected_target_pct=0.12,
            max_hold_days=22,
            thesis=f"Offline mock swing entry on {top['symbol']}.",
        )
    tel = {
        "model_name": "offline-mock",
        "requests": 1,
        "tool_calls": 1,
        "input_tokens": 150,
        "output_tokens": 50,
        "reasoning_tokens": 10,
        "output_text_tokens": 40,
        "est_paid_usd": 0.0,
        "fallback_triggered": False,
        "cache_hit": False,
    }
    return plan, tel


def _mock_monitor(ctx: MonitorContext) -> tuple[MonitorDecision, dict[str, Any]]:
    if ctx.wake_reason == "MAX_HOLD_REVIEW":
        dec = MonitorDecision(action="SELL_NOW", rationale="Offline mock max-hold exit.")
    else:
        dec = MonitorDecision(action="HOLD", rationale="Offline mock thesis intact.")
    tel = {
        "model_name": "offline-mock",
        "requests": 1,
        "tool_calls": 1,
        "input_tokens": 120,
        "output_tokens": 35,
        "reasoning_tokens": 5,
        "output_text_tokens": 30,
        "est_paid_usd": 0.0,
        "fallback_triggered": False,
        "cache_hit": False,
    }
    return dec, tel


def _run_hybrid_event_agent(
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    test_dates: list[date],
    capital: float,
    sleep_sec: float,
    primary_model: str,
    cooldown_days: int,
    flat_check_interval: int,
    offline_mock: bool,
    cache_path: Path | None,
) -> dict[str, Any]:
    broker = PaperBroker(starting_capital=capital, db_path=":memory:")
    guard = RiskGuard()
    active_pos: ActiveSwingPosition | None = None
    hold_days_list: list[int] = []
    latest_prices: dict[str, float] = {}
    recent_notes: list[str] = []
    agent_logs: list[dict[str, Any]] = []
    tel_totals = {
        "entry_calls": 0,
        "monitor_calls": 0,
        "requests": 0,
        "total_tokens": 0,
        "est_paid_usd": 0.0,
        "models_used": [],
        "keys_used": [],
        "fallback_triggers": 0,
    }

    cooldown = 0
    days_since_scout = flat_check_interval  # Trigger Day 1 check immediately.
    consecutive_quota_failures = 0
    circuit_tripped = False

    for d in test_dates:
        if circuit_tripped:
            break
        for sym, df in symbol_dfs.items():
            b = _get_bar_dict(df, d)
            if b is not None:
                latest_prices[sym] = b["Close"]

        if active_pos is not None:
            bar = _get_bar_dict(symbol_dfs[active_pos.symbol], d)
            if bar is not None:
                ev = evaluate_daily_bar(active_pos, bar)
                if ev["action"] == "EXIT":
                    trade = broker.close_position(
                        active_pos.symbol,
                        ltp=ev["price"],
                        timestamp=_as_ist_dt(d),
                        reason=ev["reason"],
                    )
                    hold_days_list.append(active_pos.days_held)
                    recent_notes.append(
                        f"{d.isoformat()}: {active_pos.symbol} {ev['reason']} net=₹{trade.net_pnl:.2f}"
                    )
                    active_pos = None
                    cooldown = cooldown_days
                    days_since_scout = 0
                elif ev["action"] == "WAKE_MONITOR":
                    feats = compute_point_in_time_features(symbol_dfs, nifty_df, d)
                    m_ctx = MonitorContext(
                        as_of_date=d,
                        position=active_pos,
                        current_close=bar["Close"],
                        wake_reason=ev["wake_reason"],
                        day_ret_pct=ev["day_ret_pct"],
                        recent_daily_bars=_get_recent_bars(symbol_dfs[active_pos.symbol], d, 5),
                        nifty_regime=feats["nifty_regime"],
                    )
                    dec, tel = (
                        _mock_monitor(m_ctx)
                        if offline_mock
                        else run_event_monitor(m_ctx, primary_model=primary_model, cache_path=cache_path)
                    )
                    active_pos.last_ai_check_day = active_pos.days_held
                    _acc_tel(tel_totals, tel, is_entry=False)
                    if not offline_mock and not tel.get("cache_hit"):
                        if tel.get("quota_exhausted"):
                            consecutive_quota_failures += 1
                        else:
                            consecutive_quota_failures = 0
                        if consecutive_quota_failures >= 2:
                            saved_n = len(_load_cache(cache_path))
                            print(
                                f"Circuit breaker tripped: all configured keys/models hit quota. "
                                f"Saved {saved_n} cached calls cleanly."
                            )
                            circuit_tripped = True
                    agent_logs.append(
                        {
                            "date": d.isoformat(),
                            "agent": "EventMonitor",
                            "wake_reason": ev["wake_reason"],
                            "symbol": active_pos.symbol,
                            "action": dec.action,
                            "conf": "-",
                            "tokens": f"{tel['input_tokens']}/{tel['output_text_tokens']}/{tel['reasoning_tokens']}",
                            "rationale": dec.rationale,
                        }
                    )
                    if dec.action == "SELL_NOW":
                        trade = broker.close_position(
                            active_pos.symbol,
                            ltp=bar["Close"],
                            timestamp=_as_ist_dt(d),
                            reason=f"AGENT_SELL_{ev['wake_reason']}",
                        )
                        hold_days_list.append(active_pos.days_held)
                        recent_notes.append(
                            f"{d.isoformat()}: {active_pos.symbol} AGENT_SELL net=₹{trade.net_pnl:.2f}"
                        )
                        active_pos = None
                        cooldown = cooldown_days
                        days_since_scout = 0
                    elif dec.action == "TIGHTEN_STOP" and dec.new_stop_pct_below_close is not None:
                        new_sl = round(bar["Close"] * (1.0 - dec.new_stop_pct_below_close), 2)
                        active_pos.current_stop = max(active_pos.current_stop, new_sl)
                    if not offline_mock and not tel.get("cache_hit") and sleep_sec > 0:
                        time.sleep(sleep_sec)
            continue

        if cooldown > 0:
            cooldown -= 1
            continue

        days_since_scout += 1
        if days_since_scout < flat_check_interval:
            continue

        days_since_scout = 0
        feats = compute_point_in_time_features(symbol_dfs, nifty_df, d)
        top5 = filter_top5_swing_candidates(feats)
        if not top5:
            continue

        filtered_feats = {"nifty_regime": feats["nifty_regime"], "stocks": top5}
        s_ctx = EntryScoutContext(as_of_date=d, features=filtered_feats, recent_notes=recent_notes)
        plan, tel = (
            _mock_scout(s_ctx)
            if offline_mock
            else run_entry_scout(s_ctx, primary_model=primary_model, cache_path=cache_path)
        )
        _acc_tel(tel_totals, tel, is_entry=True)
        if not offline_mock and not tel.get("cache_hit"):
            if tel.get("quota_exhausted"):
                consecutive_quota_failures += 1
            else:
                consecutive_quota_failures = 0
            if consecutive_quota_failures >= 2:
                saved_n = len(_load_cache(cache_path))
                print(
                    f"Circuit breaker tripped: all configured keys/models hit quota. "
                    f"Saved {saved_n} cached calls cleanly."
                )
                circuit_tripped = True
        agent_logs.append(
            {
                "date": d.isoformat(),
                "agent": "EntryScout",
                "wake_reason": feats["nifty_regime"]["regime_label"],
                "symbol": plan.symbol or "-",
                "action": plan.action,
                "conf": str(plan.conviction),
                "tokens": f"{tel['input_tokens']}/{tel['output_text_tokens']}/{tel['reasoning_tokens']}",
                "rationale": plan.thesis,
            }
        )

        if plan.action == "BUY" and plan.conviction >= 65 and plan.symbol in latest_prices:
            px = latest_prices[plan.symbol]
            qty = int(broker.available_cash // (px * (1.0 + broker.slippage_pct)))
            if qty >= 1:
                sl = round(px * (1.0 - plan.initial_stop_loss_pct), 2)
                order = OrderRequest(
                    symbol=plan.symbol,
                    side="BUY",
                    qty=qty,
                    ltp=px,
                    stop_loss=sl,
                    timestamp=_as_ist_dt(d),
                )
                if guard.check_entry(order, broker).allowed:
                    pos = broker.open_position(order)
                    active_pos = ActiveSwingPosition(
                        symbol=plan.symbol,
                        entry_date=d.isoformat(),
                        entry_price=pos.entry_price,
                        qty=pos.qty,
                        thesis=plan.thesis,
                        initial_stop=pos.stop_loss,
                        current_stop=pos.stop_loss,
                        expected_target_pct=plan.expected_target_pct,
                        max_hold_days=plan.max_hold_days,
                        highest_high=pos.entry_price,
                    )
        if not offline_mock and not tel.get("cache_hit") and sleep_sec > 0:
            time.sleep(sleep_sec)

    res = _package_lane(
        "HYBRID_EVENT_AGENT",
        broker,
        latest_prices,
        hold_days_list,
        test_dates,
        agent_logs,
        tel_totals,
    )
    broker.close()
    return res


def _acc_tel(totals: dict[str, Any], tel: dict[str, Any], is_entry: bool) -> None:
    if is_entry:
        totals["entry_calls"] += 1
    else:
        totals["monitor_calls"] += 1
    totals["requests"] += tel["requests"]
    totals["total_tokens"] += tel["input_tokens"] + tel["output_tokens"]
    totals["est_paid_usd"] = round(totals["est_paid_usd"] + tel["est_paid_usd"], 6)
    if tel["model_name"] not in totals["models_used"]:
        totals["models_used"].append(tel["model_name"])
    key_slot = tel.get("key_slot")
    if key_slot and key_slot not in ("NONE", "cached") and key_slot not in totals["keys_used"]:
        totals["keys_used"].append(key_slot)
    if tel["fallback_triggered"]:
        totals["fallback_triggers"] += 1


def _package_lane(
    name: str,
    broker: PaperBroker,
    latest_prices: dict[str, float],
    hold_days_list: list[int],
    test_dates: list[date],
    agent_logs: list[dict[str, Any]],
    tel_totals: dict[str, Any],
) -> dict[str, Any]:
    summary = broker.get_summary(latest_prices=latest_prices)
    wins = [t.net_pnl for t in broker.closed_trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in broker.closed_trades if t.net_pnl <= 0]
    win_rate = round((len(wins) / summary["total_trades"] * 100.0), 1) if summary["total_trades"] else 0.0
    avg_win = round(sum(wins) / len(wins), 2) if wins else 0.0
    avg_loss = round(sum(losses) / len(losses), 2) if losses else 0.0
    best_trade = round(max((t.net_pnl for t in broker.closed_trades), default=0.0), 2)
    worst_trade = round(min((t.net_pnl for t in broker.closed_trades), default=0.0), 2)
    avg_hold = round(sum(hold_days_list) / len(hold_days_list), 1) if hold_days_list else 0.0
    unrealized = round(
        sum(
            (latest_prices.get(sym, pos.entry_price) - pos.entry_price) * pos.qty
            for sym, pos in broker.open_positions.items()
        ),
        2,
    )
    net_ret_pct = round(
        ((summary["total_equity"] - summary["starting_capital"]) / summary["starting_capital"]) * 100.0,
        2,
    )

    brokerage_total = 0.0
    for t in broker.closed_trades:
        cb = calculate_equity_charges(
            buy_value=t.entry_price * t.qty,
            sell_value=t.exit_price * t.qty,
            is_delivery=(t.trade_type == "DELIVERY"),
        )
        brokerage_total += cb.brokerage
    brokerage_total = round(brokerage_total, 2)
    taxes_gst_total = round(summary["total_charges"] - brokerage_total, 2)

    months = sorted({d.strftime("%Y-%m") for d in test_dates})
    by_month: dict[str, list[Any]] = defaultdict(list)
    for t in broker.closed_trades:
        by_month[t.closed_at.strftime("%Y-%m")].append(t)
    monthly: list[dict[str, Any]] = []
    run_eq = broker.starting_capital
    for idx, ym in enumerate(months):
        mt = by_month.get(ym, [])
        cnt = len(mt)
        w = sum(1 for t in mt if t.net_pnl > 0)
        net_m = round(sum(t.net_pnl for t in mt), 2)
        run_eq += net_m
        monthly.append(
            {
                "month": ym,
                "trades": cnt,
                "win_rate_pct": round((w / cnt) * 100.0, 1) if cnt else 0.0,
                "gross_pnl": round(sum(t.gross_pnl for t in mt), 2),
                "charges": round(sum(t.charges for t in mt), 2),
                "slippage": round(sum(t.slippage_cost for t in mt), 2),
                "net_pnl": net_m,
                "ending_equity": round(run_eq + (unrealized if idx == len(months) - 1 else 0.0), 2),
            }
        )

    trades_list = [
        {
            "symbol": t.symbol,
            "entry_date": t.opened_at.strftime("%Y-%m-%d"),
            "exit_date": t.closed_at.strftime("%Y-%m-%d"),
            "days_held": max(1, (t.closed_at.date() - t.opened_at.date()).days),
            "trade_type": t.trade_type,
            "qty": t.qty,
            "entry_price": round(t.entry_price, 2),
            "exit_price": round(t.exit_price, 2),
            "gross_pnl": round(t.gross_pnl, 2),
            "charges": round(t.charges, 2),
            "net_pnl": round(t.net_pnl, 2),
            "exit_reason": t.exit_reason,
        }
        for t in broker.closed_trades
    ]
    open_pos_list = [
        {
            "symbol": sym,
            "qty": pos.qty,
            "entry_price": round(pos.entry_price, 2),
            "ltp": round(latest_prices.get(sym, pos.entry_price), 2),
            "stop_loss": pos.stop_loss,
            "unrealized_pnl": round((latest_prices.get(sym, pos.entry_price) - pos.entry_price) * pos.qty, 2),
        }
        for sym, pos in broker.open_positions.items()
    ]

    return {
        "lane": name,
        "summary": summary,
        "avg_hold_days": avg_hold,
        "win_rate_pct": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "unrealized_pnl": unrealized,
        "net_return_pct": net_ret_pct,
        "charge_split": {
            "brokerage": brokerage_total,
            "taxes_and_gst": taxes_gst_total,
            "slippage": summary["total_slippage"],
        },
        "trades": trades_list,
        "open_positions": open_pos_list,
        "monthly_breakdown": monthly,
        "agent_logs": agent_logs,
        "telemetry": {
            "entry_calls": tel_totals.get("entry_calls", 0),
            "monitor_calls": tel_totals.get("monitor_calls", 0),
            "requests": tel_totals.get("requests", 0),
            "total_tokens": tel_totals.get("total_tokens", 0),
            "est_paid_usd": tel_totals.get("est_paid_usd", 0.0),
            "models_used": tel_totals.get("models_used", []),
            "keys_used": tel_totals.get("keys_used", []),
            "fallback_triggers": tel_totals.get("fallback_triggers", 0),
        },
    }


def run_hybrid_backtest(
    start: str = "2026-01-01",
    capital: float = 1000.0,
    sleep_sec: float = 4.0,
    primary_model: str = "gemini-3.1-flash-lite",
    entry_cooldown_days: int = 2,
    flat_check_interval: int = 5,
    skip_ai: bool = False,
    offline_mock: bool = False,
    cache_dir: Path = CACHE_DAILY_DIR,
    api_cache_path: Path | None = DEFAULT_CACHE_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run the 3-lane (or 2-lane with --skip-ai) YTD 2026 Hybrid Swing backtest."""
    symbol_dfs, nifty_df = load_daily_cache(cache_dir)
    start_dt = date.fromisoformat(start)
    test_dates = sorted(d for d in nifty_df.index.date if d >= start_dt)
    if not test_dates:
        raise ValueError(f"No trading dates >= {start} found in {cache_dir}")

    lanes: list[dict[str, Any]] = [
        _run_nifty_buy_hold(nifty_df, test_dates, capital),
        _run_pure_math_lane(symbol_dfs, nifty_df, test_dates, capital, entry_cooldown_days),
    ]
    if not skip_ai:
        lanes.append(
            _run_hybrid_event_agent(
                symbol_dfs,
                nifty_df,
                test_dates,
                capital,
                sleep_sec,
                primary_model,
                entry_cooldown_days,
                flat_check_interval,
                offline_mock,
                None if offline_mock else api_cache_path,
            )
        )

    payload = {
        "window": {
            "start": test_dates[0].isoformat(),
            "end": test_dates[-1].isoformat(),
            "trading_days": len(test_dates),
            "universe_size": len(symbol_dfs),
            "offline_mock": offline_mock,
            "skip_ai": skip_ai,
        },
        "lanes": lanes,
    }
    if report_path is not None:
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_hybrid_report(payload: dict[str, Any]) -> None:
    """Print the complete 3-lane (or 2-lane --skip-ai) Hybrid Swing scorecard."""
    w = payload["window"]
    lanes = payload["lanes"]

    print("=" * 116)
    print(
        f"HYBRID EVENT-DRIVEN SWING 2026 ARENA | {w['start']} to {w['end']} "
        f"({w['trading_days']} trading days, universe={w['universe_size']} stocks)"
    )
    print("=" * 116)

    if len(lanes) > 2:
        l3 = lanes[2]
        print("\n1. Agent Decision & Event Log (HYBRID_EVENT_AGENT):")
        print(
            f"  {'Date':<11} {'Agent':<13} {'Wake/Regime':<16} {'Symbol':<13} {'Action':<13} "
            f"{'Cnf':>3} {'Tok(In/Out/Th)':<15}  {'Rationale'}"
        )
        print("  " + "-" * 112)
        for row in l3["agent_logs"]:
            print(
                f"  {row['date']:<11} {row['agent']:<13} {row['wake_reason']:<16} {row['symbol']:<13} "
                f"{row['action']:<13} {row['conf']:>3} {row['tokens']:<15}  {row['rationale']}"
            )

    print("\n2. Trade-by-Trade Ledgers:")
    for lane in lanes[1:]:
        print(f"\n  [{lane['lane']}] ({len(lane['trades'])} closed trades)")
        if not lane["trades"]:
            print("    (no closed trades)")
        else:
            for tr in lane["trades"]:
                print(
                    f"    - {tr['entry_date']} -> {tr['exit_date']} ({tr['days_held']:>2}d) | "
                    f"{tr['symbol']:<13} qty={tr['qty']:<3} {tr['entry_price']:.2f}->{tr['exit_price']:.2f} "
                    f"gross=₹{tr['gross_pnl']:>6.2f} chg=₹{tr['charges']:>5.2f} "
                    f"net=₹{tr['net_pnl']:>6.2f} ({tr['exit_reason']})"
                )
        if lane["open_positions"]:
            for op in lane["open_positions"]:
                print(
                    f"    Open Carry: {op['symbol']} qty={op['qty']} entry={op['entry_price']:.2f} "
                    f"ltp={op['ltp']:.2f} sl={op['stop_loss']:.2f} unrealized=₹{op['unrealized_pnl']:.2f}"
                )

    if len(lanes) > 2:
        l3 = lanes[2]
        print("\n3. Month-by-Month P&L Table (HYBRID_EVENT_AGENT):")
        print(
            f"  {'Month':<9} {'Trades':>6} {'Win%':>7} {'Gross':>9} {'Charges':>9} "
            f"{'Slippage':>9} {'Net P&L':>9} {'End Equity':>12}"
        )
        print("  " + "-" * 78)
        for m in l3["monthly_breakdown"]:
            print(
                f"  {m['month']:<9} {m['trades']:>6} {m['win_rate_pct']:>6.1f}% "
                f"{m['gross_pnl']:>9.2f} {m['charges']:>9.2f} {m['slippage']:>9.2f} "
                f"{m['net_pnl']:>9.2f} {m['ending_equity']:>12.2f}"
            )

    print("\n4. Master Comparison (Actual Free-Tier Cost: ₹0.00):")
    col_w = 24
    print(f"  {'Metric':<32} " + "".join(f"{l['lane']:<{col_w}}" for l in lanes))
    print("  " + "-" * (32 + len(lanes) * col_w))

    def _row(label: str, vals: list[str]) -> None:
        print(f"  {label:<32} " + "".join(f"{v:<{col_w}}" for v in vals))

    _row("Starting Capital", [f"₹{l['summary']['starting_capital']:.2f}" for l in lanes])
    _row("Ending Equity", [f"₹{l['summary']['total_equity']:.2f}" for l in lanes])
    _row("Realized Net P&L", [f"₹{l['summary']['net_pnl']:.2f}" for l in lanes])
    _row("Unrealized P&L", [f"₹{l['unrealized_pnl']:.2f}" for l in lanes])
    _row("Net Return %", [f"{l['net_return_pct']:+.2f}%" for l in lanes])
    _row("Total Closed Trades", [str(l["summary"]["total_trades"]) for l in lanes])
    _row("Avg Hold Days", [str(l["avg_hold_days"]) for l in lanes])
    _row("Win Rate %", [f"{l['win_rate_pct']:.1f}%" for l in lanes])
    _row("Avg Win / Avg Loss", [f"₹{l['avg_win']:.2f} / ₹{l['avg_loss']:.2f}" for l in lanes])
    _row("Best / Worst Trade", [f"₹{l['best_trade']:.2f} / ₹{l['worst_trade']:.2f}" for l in lanes])
    _row("Total Charges (Brk+Tax+DP)", [f"₹{l['summary']['total_charges']:.2f}" for l in lanes])
    _row("Total Slippage", [f"₹{l['summary']['total_slippage']:.2f}" for l in lanes])
    _row(
        "Entry / Monitor Calls",
        [f"{l['telemetry']['entry_calls']} / {l['telemetry']['monitor_calls']}" for l in lanes],
    )
    _row("Total LLM Requests", [str(l["telemetry"]["requests"]) for l in lanes])
    _row("Total Tokens", [str(l["telemetry"]["total_tokens"]) for l in lanes])
    _row("Paid-Equiv USD (Free ₹0.00)", [f"${l['telemetry']['est_paid_usd']:.5f}" for l in lanes])
    _row("Models Used", [", ".join(l["telemetry"]["models_used"]) or "-" for l in lanes])
    _row("Keys Used", [", ".join(l["telemetry"].get("keys_used", [])) or "-" for l in lanes])
    _row("Fallbacks", [str(l["telemetry"]["fallback_triggers"]) for l in lanes])
    print("=" * 116)


def main() -> None:
    """CLI entrypoint for YTD 2026 Hybrid Event-Driven Swing backtest."""
    parser = argparse.ArgumentParser(description="YTD 2026 Hybrid Swing Backtest")
    parser.add_argument("--start", default="2026-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--capital", type=float, default=1000.0, help="Starting capital (INR).")
    parser.add_argument("--sleep", type=float, default=4.0, help="Pause (sec) between live calls.")
    parser.add_argument("--model", default="gemini-3.1-flash-lite", help="Primary Gemini model.")
    parser.add_argument("--entry-cooldown-days", type=int, default=2, help="Post-exit cooldown days.")
    parser.add_argument("--flat-check-interval", type=int, default=5, help="Days between flat scout checks.")
    parser.add_argument("--skip-ai", action="store_true", help="Run NIFTY50 + HYBRID_PURE_MATH only (0 tokens).")
    parser.add_argument("--offline-mock", action="store_true", help="Use deterministic mocks.")
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_PATH), help="Output JSON report path.")
    args = parser.parse_args()

    payload = run_hybrid_backtest(
        start=args.start,
        capital=args.capital,
        sleep_sec=args.sleep,
        primary_model=args.model,
        entry_cooldown_days=args.entry_cooldown_days,
        flat_check_interval=args.flat_check_interval,
        skip_ai=args.skip_ai,
        offline_mock=args.offline_mock,
        report_path=Path(args.report_out),
    )
    print_hybrid_report(payload)


if __name__ == "__main__":
    main()
