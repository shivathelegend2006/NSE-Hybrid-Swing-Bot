"""Pure Python Wide Uncapped Trailing Stop & Event Trigger Engine (Zero LLM imports)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

V2_CONFIG: dict[str, Any] = {
    "name": "V2_LOW_CHURN_RUNNER",
    "min_close": 10.0,
    "max_close": 160.0,
    "require_nifty_above_20ema": True,
    "require_stock_20ema": True,
    "require_stock_50ema": True,
    "min_rsi": 45.0,
    "max_rsi": 68.0,
    "stop_loss_pct": 0.075,
    "stage1_trigger_pct": 0.10,
    "stage1_floor_pct": 0.020,
    "stage1_trail_pct": 0.050,
    "stage2_trigger_pct": 0.20,
    "stage2_trail_pct": 0.030,
    "max_hold_days": 40,
    "entry_cooldown_days": 3,
}


@dataclass
class ActiveSwingPosition:
    """State of a multi-week swing position managed by position_engine."""

    symbol: str
    entry_date: str
    entry_price: float
    qty: int
    thesis: str
    initial_stop: float
    current_stop: float
    expected_target_pct: float
    max_hold_days: int
    highest_high: float
    stage: int = 0
    days_held: int = 0
    last_ai_check_day: int = 0


def evaluate_daily_bar(
    pos: ActiveSwingPosition,
    bar: dict[str, float],
    stage1_trigger_pct: float = 0.06,
    stage1_floor_pct: float = 0.015,
    stage1_trail_pct: float = 0.035,
    stage2_trail_pct: float = 0.020,
) -> dict[str, Any]:
    """Process 1 daily OHLC bar strictly without intrabar cheating."""
    pos.days_held += 1
    bar_open = float(bar["Open"])
    bar_high = float(bar["High"])
    bar_low = float(bar["Low"])
    bar_close = float(bar["Close"])

    # 1. Hard stop check FIRST before ratcheting on today's high.
    if bar_low <= pos.current_stop:
        reason = (
            "TRAIL_STAGE2"
            if pos.stage == 2
            else ("TRAIL_STAGE1" if pos.stage == 1 else "STOP_LOSS")
        )
        return {
            "action": "EXIT",
            "price": min(bar_open, pos.current_stop),
            "reason": reason,
        }

    # 2. Uncapped wide trailing ratchet (strictly upward).
    pos.highest_high = max(pos.highest_high, bar_high)
    peak_gain = (pos.highest_high - pos.entry_price) / pos.entry_price
    dp_cover_floor = round(pos.entry_price * (1.0 + stage1_floor_pct), 2)

    if peak_gain >= pos.expected_target_pct:
        pos.stage = 2
        trail_s2 = round(pos.highest_high * (1.0 - stage2_trail_pct), 2)
        pos.current_stop = max(pos.current_stop, dp_cover_floor, trail_s2)
    elif peak_gain >= stage1_trigger_pct:
        pos.stage = max(pos.stage, 1)
        trail_s1 = round(pos.highest_high * (1.0 - stage1_trail_pct), 2)
        pos.current_stop = max(pos.current_stop, dp_cover_floor, trail_s1)

    # 3. Event-driven AI wake-up check.
    prev_close = bar.get("PrevClose")
    if prev_close is not None and prev_close > 0:
        day_ret = (bar_close - float(prev_close)) / float(prev_close)
    else:
        day_ret = (bar_close - bar_open) / bar_open if bar_open > 0 else 0.0

    wake_reason: str | None = None
    if abs(day_ret) >= 0.04:
        wake_reason = "SHOCK_MOVE"
    elif pos.days_held >= pos.max_hold_days:
        wake_reason = "MAX_HOLD_REVIEW"
    elif (pos.days_held - pos.last_ai_check_day) >= 5:
        wake_reason = "WEEKLY_CHECKIN"

    if wake_reason is not None:
        return {
            "action": "WAKE_MONITOR",
            "wake_reason": wake_reason,
            "day_ret_pct": round(day_ret * 100.0, 2),
        }

    return {"action": "HOLD"}
