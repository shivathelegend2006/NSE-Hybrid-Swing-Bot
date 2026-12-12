"""Unit tests for PaperBroker and 2026 NSE equity charge calculations."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_broker import OrderRequest, PaperBroker, calculate_equity_charges

IST = ZoneInfo("Asia/Kolkata")


def test_intraday_charges_math() -> None:
    """Verify exact 2026 NSE intraday charges including half-up STT rounding."""
    costs = calculate_equity_charges(buy_value=2000.0, sell_value=2000.0, is_delivery=False)

    assert costs.trade_type == "INTRADAY"
    assert costs.brokerage == pytest.approx(1.2)
    assert costs.stt == 1.0  # 2000 * 0.00025 = 0.5 -> rounded half-up to 1.0
    assert costs.stamp_duty == pytest.approx(0.06)
    assert costs.dp_charge == 0.0
    assert costs.exchange_txn == pytest.approx(0.1228)
    assert costs.sebi_fee == pytest.approx(0.004)
    assert costs.gst == pytest.approx(0.238824)
    assert costs.total_charges == pytest.approx(2.63)


def test_delivery_charges_math() -> None:
    """Verify exact 2026 NSE delivery charges including buy+sell STT and DP charge + GST."""
    costs = calculate_equity_charges(buy_value=1500.0, sell_value=1500.0, is_delivery=True)

    assert costs.trade_type == "DELIVERY"
    assert costs.brokerage == 0.0
    assert costs.stt == 4.0  # 1.5 -> 2.0 on buy + 1.5 -> 2.0 on sell
    assert costs.stamp_duty == pytest.approx(0.225)
    assert costs.dp_charge == 9.0
    assert costs.exchange_txn == pytest.approx(0.0921)
    assert costs.sebi_fee == pytest.approx(0.003)
    assert costs.gst == pytest.approx(1.637118)
    assert costs.total_charges == pytest.approx(14.96)


def test_slippage_and_no_double_subtraction() -> None:
    """Verify adverse slippage on fills and that slippage is not double-subtracted from net_pnl."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0005, db_path=":memory:")
    t0 = datetime(2026, 12, 11, 9, 30, tzinfo=IST)
    t1 = datetime(2026, 12, 11, 14, 30, tzinfo=IST)

    pos = broker.open_position(
        OrderRequest(symbol="ITC.NS", side="BUY", qty=5, ltp=100.0, stop_loss=98.0, timestamp=t0)
    )
    assert pos.entry_price == pytest.approx(100.05)

    trade = broker.close_position("ITC.NS", ltp=110.0, timestamp=t1, reason="TARGET")
    assert trade.exit_price == pytest.approx(109.945)

    expected_gross = (109.945 - 100.05) * 5
    assert trade.gross_pnl == pytest.approx(expected_gross, abs=1e-4)
    assert trade.slippage_cost > 0
    assert trade.net_pnl == pytest.approx(expected_gross - trade.charges, abs=1e-4)
    broker.close()


def test_cash_lock_and_intraday_vs_delivery_sqlite(tmp_path: Path) -> None:
    """Verify 1x cash locking, intraday vs delivery tagging, and SQLite persistence."""
    db_file = tmp_path / "test_ledger.db"
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0, db_path=str(db_file))

    day1_open = datetime(2026, 12, 10, 10, 0, tzinfo=IST)
    day1_close = datetime(2026, 12, 10, 15, 0, tzinfo=IST)
    day2_open = datetime(2026, 12, 10, 15, 10, tzinfo=IST)
    day2_close = datetime(2026, 12, 11, 9, 20, tzinfo=IST)

    # Exceeding 1x cash fails
    with pytest.raises(ValueError, match="Insufficient cash"):
        broker.open_position(
            OrderRequest(
                symbol="TATASTEEL.NS", side="BUY", qty=7, ltp=160.0, stop_loss=155.0, timestamp=day1_open
            )
        )

    # Same-day intraday trade
    broker.open_position(
        OrderRequest(
            symbol="TATASTEEL.NS", side="BUY", qty=5, ltp=160.0, stop_loss=155.0, timestamp=day1_open
        )
    )
    assert broker.available_cash == pytest.approx(200.0)
    t_intra = broker.close_position("TATASTEEL.NS", ltp=162.0, timestamp=day1_close)
    assert t_intra.trade_type == "INTRADAY"

    # Overnight delivery trade
    broker.open_position(
        OrderRequest(
            symbol="ITC.NS", side="BUY", qty=2, ltp=300.0, stop_loss=290.0, timestamp=day2_open
        )
    )
    t_deliv = broker.close_position("ITC.NS", ltp=310.0, timestamp=day2_close)
    assert t_deliv.trade_type == "DELIVERY"

    summary = broker.get_summary()
    assert summary["total_trades"] == 2
    assert summary["intraday_trades"] == 1
    assert summary["delivery_trades"] == 1
    broker.close()

    conn = sqlite3.connect(db_file)
    rows = conn.execute("SELECT symbol, trade_type FROM trades ORDER BY id").fetchall()
    conn.close()
    assert rows == [("TATASTEEL.NS", "INTRADAY"), ("ITC.NS", "DELIVERY")]


def test_daily_metrics_isolated_by_date() -> None:
    """Verify realized P&L and entry counts are isolated by IST calendar date."""
    broker = PaperBroker(starting_capital=1000.0, slippage_pct=0.0, db_path=":memory:")
    d1_t1 = datetime(2026, 12, 10, 9, 30, tzinfo=IST)
    d1_t2 = datetime(2026, 12, 10, 11, 0, tzinfo=IST)
    d2_t1 = datetime(2026, 12, 11, 9, 30, tzinfo=IST)

    broker.open_position(
        OrderRequest(symbol="TATASTEEL.NS", side="BUY", qty=5, ltp=160.0, stop_loss=155.0, timestamp=d1_t1)
    )
    t1 = broker.close_position("TATASTEEL.NS", ltp=165.0, timestamp=d1_t2)

    broker.open_position(
        OrderRequest(symbol="ITC.NS", side="BUY", qty=2, ltp=300.0, stop_loss=290.0, timestamp=d2_t1)
    )

    assert broker.get_daily_entry_count(d1_t1.date()) == 1
    assert broker.get_daily_entry_count(d2_t1.date()) == 1
    assert broker.get_daily_realized_net_pnl(d1_t1.date()) == pytest.approx(t1.net_pnl)
    assert broker.get_daily_realized_net_pnl(d2_t1.date()) == 0.0
    broker.close()
