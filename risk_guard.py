"""Phase 3 Risk Guard: pre-trade brakes for 1x cash, long-only NSE paper trading."""

from __future__ import annotations

from pydantic import BaseModel

from paper_broker import OrderRequest, PaperBroker, to_ist_date


class RiskDecision(BaseModel):
    """Result of pre-trade risk validation."""

    allowed: bool
    reason: str


class RiskGuard:
    """Deterministic pre-trade risk checks isolated from AI and strategy."""

    def __init__(
        self,
        max_daily_loss: float = 100.0,
        max_trades_per_day: int = 6,
    ) -> None:
        self.max_daily_loss = max_daily_loss
        self.max_trades_per_day = max_trades_per_day

    def check_entry(self, order: OrderRequest, broker: PaperBroker) -> RiskDecision:
        """Validate all entry constraints for the order's IST calendar date."""
        order_date = to_ist_date(order.timestamp)

        if order.side != "BUY":
            return RiskDecision(
                allowed=False,
                reason="Only BUY entries are permitted (1x cash equity, long-only).",
            )

        if broker.get_daily_realized_net_pnl(order_date) <= -self.max_daily_loss:
            return RiskDecision(
                allowed=False,
                reason=f"Daily loss limit of ₹{self.max_daily_loss:.2f} reached for {order_date}.",
            )

        if broker.get_daily_entry_count(order_date) >= self.max_trades_per_day:
            return RiskDecision(
                allowed=False,
                reason=f"Max {self.max_trades_per_day} entries/day reached for {order_date}.",
            )

        if order.qty <= 0 or order.ltp <= 0:
            return RiskDecision(
                allowed=False,
                reason="Order qty and ltp must be strictly positive.",
            )

        if order.stop_loss is None or order.stop_loss <= 0 or order.stop_loss >= order.ltp:
            return RiskDecision(
                allowed=False,
                reason="Valid stop_loss strictly below ltp and > 0 is required.",
            )

        if order.symbol in broker.open_positions:
            return RiskDecision(
                allowed=False,
                reason=f"Open position already exists for {order.symbol}.",
            )

        estimated_cost = order.qty * order.ltp * (1 + broker.slippage_pct)
        if estimated_cost > broker.available_cash:
            return RiskDecision(
                allowed=False,
                reason=(
                    f"Order cost ₹{estimated_cost:.2f} exceeds available cash "
                    f"₹{broker.available_cash:.2f} (1x cash cap)."
                ),
            )

        return RiskDecision(allowed=True, reason="OK")
