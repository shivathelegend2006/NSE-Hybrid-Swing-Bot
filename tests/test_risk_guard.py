"""Unit tests for RiskGuard pre-trade brakes."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_broker import OrderRequest, PaperBroker
from risk_guard import RiskGuard

IST = ZoneInfo("Asia/Kolkata")


def test_blocks_sell_short_entry() -> None:
    """RiskGuard must reject SELL entries (long-only 1x cash)."""
    broker = PaperBroker(starting_capital=1000.0, db_path=":memory:")
    guard = RiskGuard()
    order = OrderRequest(
        symbol="TATASTEEL.NS",
        side="SELL",
        qty=2,
        ltp=160.0,
        stop_loss=165.0,
        timestamp=datetime(2026, 12, 11, 10, 0, tzinfo=IST),
    )

    decision = guard.check_entry(order, broker)
    assert decision.allowed is False
    broker.close()


def test_blocks_missing_or_invalid_stop_loss() -> None:
    """RiskGuard must reject None, <= 0, or >= ltp stop-loss values."""
    broker = PaperBroker(starting_capital=1000.0, db_path=":memory:")
    guard = RiskGuard()
    ts = datetime(2026, 12, 11, 10, 0, tzinfo=IST)

    for bad_sl in (None, 0.0, -5.0, 160.0, 165.0):
        order = OrderRequest(
            symbol="TATASTEEL.NS", side="BUY", qty=2, ltp=160.0, stop_loss=bad_sl, timestamp=ts
        )
        decision = guard.check_entry(order, broker)
        assert decision.allowed is False
    broker.close()


def test_blocks_order_exceeding_available_cash() -> None:
    """RiskGuard must reject orders exceeding available 1x cash."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0005, db_path=":memory:")
    guard = RiskGuard()
    order = OrderRequest(
        symbol="SBIN.NS",
        side="BUY",
        qty=1,
        ltp=1125.0,
        stop_loss=1100.0,
        timestamp=datetime(2026, 12, 11, 10, 0, tzinfo=IST),
    )

    decision = guard.check_entry(order, broker)
    assert decision.allowed is False
    broker.close()


def test_blocks_seventh_entry_same_day() -> None:
    """RiskGuard must reject a 7th entry on the same IST date after 6 entries."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0, db_path=":memory:")
    guard = RiskGuard(max_trades_per_day=6)
    base_ts = datetime(2026, 12, 11, 9, 20, tzinfo=IST)

    for i in range(6):
        entry_ts = base_ts + timedelta(minutes=i * 10)
        exit_ts = entry_ts + timedelta(minutes=5)
        order = OrderRequest(
            symbol="TATASTEEL.NS", side="BUY", qty=1, ltp=160.0, stop_loss=155.0, timestamp=entry_ts
        )
        assert guard.check_entry(order, broker).allowed is True
        broker.open_position(order)
        broker.close_position("TATASTEEL.NS", ltp=160.0, timestamp=exit_ts)

    seventh = OrderRequest(
        symbol="TATASTEEL.NS",
        side="BUY",
        qty=1,
        ltp=160.0,
        stop_loss=155.0,
        timestamp=base_ts + timedelta(minutes=60),
    )
    decision = guard.check_entry(seventh, broker)
    assert decision.allowed is False
    broker.close()


def test_daily_loss_lockout_and_next_day_unlock() -> None:
    """RiskGuard must lock out Day 1 at <= -100 INR realized net P&L and unlock on Day 2."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0, db_path=":memory:")
    guard = RiskGuard(max_daily_loss=100.0)

    d1_entry = datetime(2026, 12, 10, 9, 30, tzinfo=IST)
    d1_exit = datetime(2026, 12, 10, 10, 0, tzinfo=IST)
    d1_next = datetime(2026, 12, 10, 11, 0, tzinfo=IST)
    d2_entry = datetime(2026, 12, 11, 9, 20, tzinfo=IST)

    loss_order = OrderRequest(
        symbol="TATASTEEL.NS", side="BUY", qty=5, ltp=160.0, stop_loss=135.0, timestamp=d1_entry
    )
    broker.open_position(loss_order)
    trade = broker.close_position("TATASTEEL.NS", ltp=138.0, timestamp=d1_exit, reason="STOP_LOSS")
    assert trade.net_pnl <= -100.0

    # Blocked on Day 1
    blocked = OrderRequest(
        symbol="ITC.NS", side="BUY", qty=1, ltp=300.0, stop_loss=290.0, timestamp=d1_next
    )
    assert guard.check_entry(blocked, broker).allowed is False

    # Unlocks cleanly on Day 2
    unlocked = OrderRequest(
        symbol="ITC.NS", side="BUY", qty=1, ltp=300.0, stop_loss=290.0, timestamp=d2_entry
    )
    decision = guard.check_entry(unlocked, broker)
    assert decision.allowed is True
    assert decision.reason == "OK"
    broker.close()


def test_allows_late_afternoon_entry_for_overnight_carry() -> None:
    """RiskGuard must allow a valid 800 INR order at 3:10 PM IST (no intraday cutoff)."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0005, db_path=":memory:")
    guard = RiskGuard()
    order = OrderRequest(
        symbol="TATASTEEL.NS",
        side="BUY",
        qty=5,
        ltp=160.0,
        stop_loss=155.0,
        timestamp=datetime(2026, 12, 11, 15, 10, tzinfo=IST),
    )

    decision = guard.check_entry(order, broker)
    assert decision.allowed is True
    assert decision.reason == "OK"
    broker.close()
