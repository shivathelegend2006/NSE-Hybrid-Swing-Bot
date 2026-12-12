"""Phase 3 Paper Broker: 1x cash-only, overnight-capable NSE equity simulator."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

IST = ZoneInfo("Asia/Kolkata")


class OrderRequest(BaseModel):
    """Incoming order request for paper execution."""

    symbol: str
    side: Literal["BUY", "SELL"]
    qty: int
    ltp: float
    stop_loss: float | None = None
    timestamp: datetime


class Position(BaseModel):
    """Currently open long equity position."""

    symbol: str
    qty: int
    entry_price: float
    stop_loss: float
    opened_at: datetime


class CostBreakdown(BaseModel):
    """Detailed 2026 NSE equity transaction cost breakdown."""

    trade_type: Literal["INTRADAY", "DELIVERY"]
    brokerage: float
    stt: float
    exchange_txn: float
    sebi_fee: float
    stamp_duty: float
    dp_charge: float
    gst: float
    total_charges: float
    slippage_cost: float


class TradeRecord(BaseModel):
    """Completed round-trip trade record."""

    symbol: str
    trade_type: Literal["INTRADAY", "DELIVERY"]
    qty: int
    entry_price: float
    exit_price: float
    opened_at: datetime
    closed_at: datetime
    gross_pnl: float
    charges: float
    slippage_cost: float
    net_pnl: float
    exit_reason: str


def to_ist_date(ts: datetime) -> date:
    """Return the Asia/Kolkata calendar date for a timestamp (or naive date)."""
    if ts.tzinfo is not None:
        return ts.astimezone(IST).date()
    return ts.date()


def _round_half_up_rupee(value: float) -> float:
    """Round a rupee amount half-up to the nearest whole rupee."""
    return float(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def calculate_equity_charges(
    buy_value: float,
    sell_value: float,
    is_delivery: bool,
    intraday_brokerage_rate: float = 0.0003,
    intraday_brokerage_cap: float = 5.0,
    delivery_brokerage_rate: float = 0.0,
    dp_charge_base: float = 9.0,
    slippage_cost: float = 0.0,
) -> CostBreakdown:
    """Calculate exact 2026 NSE equity intraday or delivery charges."""
    turnover = buy_value + sell_value

    if is_delivery:
        trade_type: Literal["INTRADAY", "DELIVERY"] = "DELIVERY"
        brokerage = turnover * delivery_brokerage_rate
        stt = _round_half_up_rupee(buy_value * 0.001) + _round_half_up_rupee(sell_value * 0.001)
        stamp_duty = buy_value * 0.00015
        dp_charge = dp_charge_base
    else:
        trade_type = "INTRADAY"
        brokerage = min(buy_value * intraday_brokerage_rate, intraday_brokerage_cap) + min(
            sell_value * intraday_brokerage_rate, intraday_brokerage_cap
        )
        stt = _round_half_up_rupee(sell_value * 0.00025)
        stamp_duty = buy_value * 0.00003
        dp_charge = 0.0

    exchange_txn = turnover * 0.0000307
    sebi_fee = turnover * 0.000001
    gst = (brokerage + exchange_txn + sebi_fee + dp_charge) * 0.18
    total_charges = round(brokerage + stt + exchange_txn + sebi_fee + stamp_duty + dp_charge + gst, 2)

    return CostBreakdown(
        trade_type=trade_type,
        brokerage=brokerage,
        stt=stt,
        exchange_txn=exchange_txn,
        sebi_fee=sebi_fee,
        stamp_duty=stamp_duty,
        dp_charge=dp_charge,
        gst=gst,
        total_charges=total_charges,
        slippage_cost=slippage_cost,
    )


class PaperBroker:
    """1x cash-only, long-only, overnight-capable paper broker with SQLite trade ledger."""

    def __init__(
        self,
        starting_capital: float = 1000.0,
        slippage_pct: float = 0.0005,
        db_path: str = "ledger.db",
        intraday_brokerage_rate: float = 0.0003,
        intraday_brokerage_cap: float = 5.0,
        delivery_brokerage_rate: float = 0.0,
        dp_charge_base: float = 9.0,
    ) -> None:
        self.starting_capital = starting_capital
        self.available_cash = starting_capital
        self.slippage_pct = slippage_pct
        self.db_path = db_path
        self.intraday_brokerage_rate = intraday_brokerage_rate
        self.intraday_brokerage_cap = intraday_brokerage_cap
        self.delivery_brokerage_rate = delivery_brokerage_rate
        self.dp_charge_base = dp_charge_base

        self.open_positions: dict[str, Position] = {}
        self.closed_trades: list[TradeRecord] = []

        self._conn = sqlite3.connect(self.db_path)
        self._init_db()

    def _init_db(self) -> None:
        """Create the trades table if it does not already exist."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                trade_type TEXT NOT NULL,
                qty INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                opened_at TEXT NOT NULL,
                closed_at TEXT NOT NULL,
                gross_pnl REAL NOT NULL,
                charges REAL NOT NULL,
                slippage_cost REAL NOT NULL,
                net_pnl REAL NOT NULL,
                exit_reason TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _record_trade_db(self, trade: TradeRecord) -> None:
        """Persist a closed trade record to SQLite."""
        self._conn.execute(
            """
            INSERT INTO trades (
                symbol, trade_type, qty, entry_price, exit_price,
                opened_at, closed_at, gross_pnl, charges, slippage_cost,
                net_pnl, exit_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.symbol,
                trade.trade_type,
                trade.qty,
                trade.entry_price,
                trade.exit_price,
                trade.opened_at.isoformat(),
                trade.closed_at.isoformat(),
                trade.gross_pnl,
                trade.charges,
                trade.slippage_cost,
                trade.net_pnl,
                trade.exit_reason,
            ),
        )
        self._conn.commit()

    def get_daily_realized_net_pnl(self, trading_date: date) -> float:
        """Return total realized net P&L for trades closed on the given IST date."""
        return sum(
            t.net_pnl for t in self.closed_trades if to_ist_date(t.closed_at) == trading_date
        )

    def get_daily_entry_count(self, trading_date: date) -> int:
        """Return count of positions opened on the given IST date (open + closed)."""
        open_count = sum(
            1 for p in self.open_positions.values() if to_ist_date(p.opened_at) == trading_date
        )
        closed_count = sum(
            1 for t in self.closed_trades if to_ist_date(t.opened_at) == trading_date
        )
        return open_count + closed_count

    def open_position(self, order: OrderRequest) -> Position:
        """Open a long-only 1x cash position with adverse buy slippage."""
        if order.side != "BUY":
            raise ValueError("PaperBroker is long-only; only BUY entries are supported.")
        if order.symbol in self.open_positions:
            raise ValueError(f"Position already open for {order.symbol}.")
        if order.qty <= 0 or order.ltp <= 0:
            raise ValueError("Order qty and ltp must be positive.")
        if order.stop_loss is None or order.stop_loss <= 0 or order.stop_loss >= order.ltp:
            raise ValueError("Valid stop_loss strictly below ltp and > 0 is required.")

        fill_price = order.ltp * (1 + self.slippage_pct)
        required_cash = fill_price * order.qty
        if required_cash > self.available_cash:
            raise ValueError(
                f"Insufficient cash: required {required_cash:.2f}, available {self.available_cash:.2f}."
            )

        self.available_cash -= required_cash
        position = Position(
            symbol=order.symbol,
            qty=order.qty,
            entry_price=fill_price,
            stop_loss=order.stop_loss,
            opened_at=order.timestamp,
        )
        self.open_positions[order.symbol] = position
        return position

    def close_position(
        self, symbol: str, ltp: float, timestamp: datetime, reason: str = "SIGNAL"
    ) -> TradeRecord:
        """Close an open position, compute intraday/delivery charges, and persist to SQLite."""
        if symbol not in self.open_positions:
            raise ValueError(f"No open position found for {symbol}.")
        if ltp <= 0:
            raise ValueError("Exit ltp must be positive.")

        pos = self.open_positions.pop(symbol)
        exit_price = ltp * (1 - self.slippage_pct)

        is_delivery = to_ist_date(timestamp) > to_ist_date(pos.opened_at)
        buy_value = pos.entry_price * pos.qty
        sell_value = exit_price * pos.qty

        buy_slippage = (pos.entry_price - (pos.entry_price / (1 + self.slippage_pct))) * pos.qty
        sell_slippage = (ltp - exit_price) * pos.qty
        slippage_cost = round(buy_slippage + sell_slippage, 4)

        costs = calculate_equity_charges(
            buy_value=buy_value,
            sell_value=sell_value,
            is_delivery=is_delivery,
            intraday_brokerage_rate=self.intraday_brokerage_rate,
            intraday_brokerage_cap=self.intraday_brokerage_cap,
            delivery_brokerage_rate=self.delivery_brokerage_rate,
            dp_charge_base=self.dp_charge_base,
            slippage_cost=slippage_cost,
        )

        gross_pnl = (exit_price - pos.entry_price) * pos.qty
        net_pnl = gross_pnl - costs.total_charges
        self.available_cash += sell_value - costs.total_charges

        trade = TradeRecord(
            symbol=symbol,
            trade_type=costs.trade_type,
            qty=pos.qty,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            opened_at=pos.opened_at,
            closed_at=timestamp,
            gross_pnl=round(gross_pnl, 4),
            charges=costs.total_charges,
            slippage_cost=slippage_cost,
            net_pnl=round(net_pnl, 4),
            exit_reason=reason,
        )
        self.closed_trades.append(trade)
        self._record_trade_db(trade)
        return trade

    def get_summary(self, latest_prices: dict[str, float] | None = None) -> dict:
        """Return portfolio equity, cash, trade counts, and P&L breakdown."""
        prices = latest_prices or {}
        open_market_value = sum(
            pos.qty * prices.get(sym, pos.entry_price)
            for sym, pos in self.open_positions.items()
        )
        total_equity = self.available_cash + open_market_value
        intraday_count = sum(1 for t in self.closed_trades if t.trade_type == "INTRADAY")
        delivery_count = sum(1 for t in self.closed_trades if t.trade_type == "DELIVERY")

        return {
            "starting_capital": round(self.starting_capital, 2),
            "available_cash": round(self.available_cash, 2),
            "open_positions_market_value": round(open_market_value, 2),
            "total_equity": round(total_equity, 2),
            "total_trades": len(self.closed_trades),
            "intraday_trades": intraday_count,
            "delivery_trades": delivery_count,
            "gross_pnl": round(sum(t.gross_pnl for t in self.closed_trades), 2),
            "total_charges": round(sum(t.charges for t in self.closed_trades), 2),
            "total_slippage": round(sum(t.slippage_cost for t in self.closed_trades), 2),
            "net_pnl": round(sum(t.net_pnl for t in self.closed_trades), 2),
        }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
