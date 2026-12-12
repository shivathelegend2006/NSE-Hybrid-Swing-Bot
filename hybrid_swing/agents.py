"""Single-Shot EntryScout & EventMonitor Agents with Multi-Key Interleaved Failover."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from hybrid_swing.position_engine import ActiveSwingPosition

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DEFAULT_CACHE_PATH = BASE_DIR / "hybrid_api_cache.json"
PROMPT_VERSION = "v2"
DEFAULT_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

load_dotenv(dotenv_path=ROOT_DIR / ".env")
logger = logging.getLogger(__name__)

_EXHAUSTED_SLOTS: set[tuple[str, str]] = set()


def reset_exhausted_slots() -> None:
    """Clear exhausted (model, key_label) slots (used in tests or new sessions)."""
    _EXHAUSTED_SLOTS.clear()


def load_api_keys() -> list[tuple[str, str]]:
    """Load and deduplicate Gemini API keys from env/.env without ever exposing values."""
    load_dotenv(dotenv_path=ROOT_DIR / ".env")
    raw_candidates: list[str] = []
    for env_name in ("GOOGLE_API_KEY", "GOOGLE_API_KEY_2", "GOOGLE_API_KEY_3"):
        val = (os.getenv(env_name) or "").strip()
        if val:
            raw_candidates.append(val)

    csv_keys = (os.getenv("GOOGLE_API_KEYS") or "").strip()
    if csv_keys:
        for item in csv_keys.split(","):
            val = item.strip()
            if val:
                raw_candidates.append(val)

    seen: set[str] = set()
    keys: list[tuple[str, str]] = []
    for val in raw_candidates:
        if val not in seen:
            seen.add(val)
            keys.append((f"key#{len(keys) + 1}", val))
    return keys


def _strip_google_prefix(model_name: str) -> str:
    clean = model_name.strip()
    return clean.split(":", 1)[1] if clean.startswith("google:") else clean


def build_interleaved_slots(
    primary_model: str | None = None,
    keys: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str, str]]:
    """Build interleaved [(model, key_label, key_val)] skipping exhausted slots."""
    active_keys = load_api_keys() if keys is None else keys
    if not active_keys:
        return []

    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    first = _strip_google_prefix(primary_model or env_model or DEFAULT_MODELS[0])
    models = [first] + [m for m in DEFAULT_MODELS if m != first]

    slots: list[tuple[str, str, str]] = []
    for model_name in models:
        for key_label, key_val in active_keys:
            if (model_name, key_label) not in _EXHAUSTED_SLOTS:
                slots.append((model_name, key_label, key_val))
    return slots


def extract_root_error(exc: BaseException) -> str:
    """Extract concise root error code/status from nested sub-exceptions or causes."""
    nested = getattr(exc, "exceptions", None)
    if nested:
        parts = [extract_root_error(sub) for sub in nested]
        for p in parts:
            if any(code in p for code in ("429", "503", "400", "401", "403", "404")):
                return p
        return parts[0]

    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    status_code = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    msg = str(exc)

    if status_code is not None:
        status_str = ""
        if isinstance(body, dict):
            err = body.get("error", {})
            if isinstance(err, dict):
                status_str = str(err.get("status") or err.get("message") or "")
        return f"{status_code} {status_str}".strip()

    for code, label in (
        ("429", "429 RESOURCE_EXHAUSTED"),
        ("RESOURCE_EXHAUSTED", "429 RESOURCE_EXHAUSTED"),
        ("503", "503 UNAVAILABLE"),
        ("UNAVAILABLE", "503 UNAVAILABLE"),
        ("400", "400 INVALID_ARGUMENT"),
        ("401", "401 UNAUTHENTICATED"),
        ("403", "403 PERMISSION_DENIED"),
        ("404", "404 NOT_FOUND"),
    ):
        if code in msg:
            return label

    if cause is not None and cause is not exc:
        cause_str = extract_root_error(cause)
        if cause_str:
            return cause_str

    return f"{type(exc).__name__}: {msg[:140]}"


def _is_quota_error(err_str: str) -> bool:
    upper = err_str.upper()
    return "429" in upper or "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper


def _is_transient_error(err_str: str) -> bool:
    upper = err_str.upper()
    return any(tok in upper for tok in ("503", "UNAVAILABLE", "TIMEOUT", "TIMED OUT", "CONNECTION"))


@dataclass
class EntryScoutContext:
    """Point-in-time context for EntryScoutAgent."""

    as_of_date: date
    features: dict[str, Any]
    recent_notes: list[str] = field(default_factory=list)
    headlines_by_symbol: dict[str, list[dict[str, str]]] = field(default_factory=dict)


class SwingEntryPlan(BaseModel):
    """Structured multi-week entry decision."""

    action: Literal["BUY", "WAIT_IN_CASH"]
    symbol: str | None = None
    conviction: int = Field(ge=0, le=100)
    initial_stop_loss_pct: float = Field(default=0.06, ge=0.045, le=0.08)
    expected_target_pct: float = Field(default=0.12, ge=0.08, le=0.22)
    max_hold_days: int = Field(default=22, ge=12, le=35)
    thesis: str

    @model_validator(mode="after")
    def validate_buy_symbol(self) -> "SwingEntryPlan":
        if self.action == "BUY" and not (self.symbol and self.symbol.strip()):
            raise ValueError("symbol must be non-empty when action == 'BUY'.")
        return self


@dataclass
class MonitorContext:
    """Point-in-time context for EventMonitorAgent."""

    as_of_date: date
    position: ActiveSwingPosition
    current_close: float
    wake_reason: str
    day_ret_pct: float
    recent_daily_bars: list[dict[str, Any]]
    nifty_regime: dict[str, Any]
    headlines: list[dict[str, str]] = field(default_factory=list)


class MonitorDecision(BaseModel):
    """Structured event-driven position review decision."""

    action: Literal["HOLD", "TIGHTEN_STOP", "SELL_NOW"]
    new_stop_pct_below_close: float | None = Field(default=None, ge=0.015, le=0.05)
    rationale: str

    @model_validator(mode="after")
    def validate_tighten_stop(self) -> "MonitorDecision":
        if self.action == "TIGHTEN_STOP" and self.new_stop_pct_below_close is None:
            raise ValueError("new_stop_pct_below_close is required when action == 'TIGHTEN_STOP'.")
        return self


_SCOUT_INSTRUCTIONS = (
    "You are a disciplined multi-week NSE swing investor running ₹1,000 cash (1x, delivery fees "
    "~1.3% round-trip). Python has ALREADY verified that Nifty 50 is NOT in a bearish crash and "
    "has pre-filtered the Top 5 strongest multi-week candidates above their 50-EMA. Your job is to "
    "select the #1 best multi-week swing setup (action='BUY', conviction >= 65) favoring strong "
    "20-day relative strength vs. Nifty, healthy volume, and room to run (RSI under 72). Only "
    "return WAIT_IN_CASH if ALL 5 candidates are severely overextended blow-off tops or breaking "
    "down. Keep thesis to 1-2 crisp sentences."
)

_MONITOR_INSTRUCTIONS = (
    "You are a disciplined swing position manager awakened ONLY by a major event or weekly review. "
    "Analyze the provided position & market JSON brief. Do NOT panic-sell healthy pullbacks while "
    "the thesis and stop-loss are intact. Emit SELL_NOW if the thesis broke (heavy breakdown on "
    "high volume, Nifty turning bearish while losing momentum, negative news shock, or stagnant "
    "dead money at MAX_HOLD_REVIEW). Emit TIGHTEN_STOP to protect large unrealized gains (>= +5%) "
    "if momentum is stalling. Keep rationale to 1 crisp sentence."
)


def _execute_slot(
    model_name: str,
    api_key: str,
    output_type: type[Any],
    instructions: str,
    prompt: str,
) -> Any:
    """Execute one single-shot PydanticAI request against a specific (model, api_key) slot."""
    google_model = GoogleModel(model_name, provider=GoogleProvider(api_key=api_key))
    agent = Agent(google_model, output_type=output_type, instructions=instructions)
    return agent.run_sync(prompt, usage_limits=UsageLimits(request_limit=2))


def _extract_telemetry(result: Any, model_name: str, key_label: str, fallback_triggered: bool) -> dict[str, Any]:
    usage = getattr(result, "usage", None)
    details = getattr(usage, "details", None) or {}
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    reasoning_tokens = int(
        getattr(usage, "output_reasoning_tokens", 0) or details.get("thoughts_tokens", 0) or 0
    )
    output_text_tokens = int(
        getattr(usage, "output_text_tokens", 0)
        or details.get("text_candidates_tokens", 0)
        or max(0, output_tokens - reasoning_tokens)
    )
    cost_val = getattr(usage, "cost", None)
    return {
        "model_name": model_name,
        "key_slot": key_label,
        "requests": int(getattr(usage, "requests", 0) or 0),
        "tool_calls": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "output_text_tokens": output_text_tokens,
        "est_paid_usd": round(float(cost_val), 6) if cost_val is not None else 0.0,
        "fallback_triggered": fallback_triggered,
        "quota_exhausted": False,
        "cache_hit": False,
    }


def _run_with_failover(
    output_type: type[Any],
    instructions: str,
    prompt: str,
    primary_model: str | None = None,
) -> tuple[Any | None, dict[str, Any], str]:
    """Try interleaved (model, key) slots, marking 429 slots exhausted and retrying 503 once."""
    slots = build_interleaved_slots(primary_model=primary_model)
    if not slots:
        return (
            None,
            {
                "model_name": "FALLBACK",
                "key_slot": "NONE",
                "requests": 0,
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "output_text_tokens": 0,
                "est_paid_usd": 0.0,
                "fallback_triggered": True,
                "quota_exhausted": True,
                "cache_hit": False,
            },
            "All (model, key) slots exhausted or no API keys configured.",
        )

    last_err = "Unknown error"
    saw_quota = False
    for idx, (model_name, key_label, key_val) in enumerate(slots):
        if (model_name, key_label) in _EXHAUSTED_SLOTS:
            continue

        for attempt in range(2):
            try:
                result = _execute_slot(model_name, key_val, output_type, instructions, prompt)
                tel = _extract_telemetry(
                    result,
                    model_name=model_name,
                    key_label=key_label,
                    fallback_triggered=(idx > 0),
                )
                return result.output, tel, ""
            except Exception as exc:
                last_err = extract_root_error(exc)
                if _is_quota_error(last_err):
                    saw_quota = True
                    _EXHAUSTED_SLOTS.add((model_name, key_label))
                    logger.warning("Slot (%s, %s) hit quota (%s); failing over.", model_name, key_label, last_err)
                    break  # Never sleep/retry on 429.
                if _is_transient_error(last_err) and attempt == 0:
                    logger.warning("Slot (%s, %s) transient (%s); retrying in 5s...", model_name, key_label, last_err)
                    time.sleep(5.0)
                    continue
                logger.warning("Slot (%s, %s) failed (%s); failing over.", model_name, key_label, last_err)
                break

    return (
        None,
        {
            "model_name": "FALLBACK",
            "key_slot": "NONE",
            "requests": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "output_text_tokens": 0,
            "est_paid_usd": 0.0,
            "fallback_triggered": True,
            "quota_exhausted": saw_quota or (not build_interleaved_slots(primary_model=primary_model)),
            "cache_hit": False,
        },
        last_err,
    )


def _load_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache_path: Path | None, data: dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_entry_scout(
    ctx: EntryScoutContext,
    primary_model: str | None = None,
    cache_path: Path | None = None,
) -> tuple[SwingEntryPlan, dict[str, Any]]:
    """Run single-shot EntryScoutAgent with versioned cache and multi-key failover."""
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    chosen = _strip_google_prefix(primary_model or env_model or DEFAULT_MODELS[0])
    cache_key = f"{PROMPT_VERSION}|{chosen}|entry|{ctx.as_of_date.isoformat()}"
    cache_data = _load_cache(cache_path)
    if cache_key in cache_data:
        cached = cache_data[cache_key]
        tel = {
            **cached["telemetry"],
            "key_slot": cached["telemetry"].get("key_slot", "cached"),
            "requests": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "output_text_tokens": 0,
            "est_paid_usd": 0.0,
            "quota_exhausted": False,
            "cache_hit": True,
        }
        return SwingEntryPlan(**cached["output"]), tel

    brief = {
        "as_of_date": ctx.as_of_date.isoformat(),
        "nifty_regime": ctx.features.get("nifty_regime", {}),
        "stocks": ctx.features.get("stocks", []),
        "recent_notes": ctx.recent_notes[-3:],
        "headlines_by_symbol": ctx.headlines_by_symbol,
    }
    prompt = f"Evaluate multi-week swing entry opportunities from this brief:\n{json.dumps(brief, separators=(',', ':'))}"

    output, tel, err = _run_with_failover(
        output_type=SwingEntryPlan,
        instructions=_SCOUT_INSTRUCTIONS,
        prompt=prompt,
        primary_model=primary_model,
    )
    if output is not None:
        if cache_path is not None:
            cache_data[cache_key] = {"output": output.model_dump(), "telemetry": tel}
            _save_cache(cache_path, cache_data)
        return output, tel

    return (
        SwingEntryPlan(
            action="WAIT_IN_CASH",
            symbol=None,
            conviction=0,
            thesis=f"Fallback wait ({err})",
        ),
        tel,
    )


def run_event_monitor(
    ctx: MonitorContext,
    primary_model: str | None = None,
    cache_path: Path | None = None,
) -> tuple[MonitorDecision, dict[str, Any]]:
    """Run single-shot EventMonitorAgent with versioned cache and multi-key failover."""
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    chosen = _strip_google_prefix(primary_model or env_model or DEFAULT_MODELS[0])
    cache_key = f"{PROMPT_VERSION}|{chosen}|monitor|{ctx.as_of_date.isoformat()}|{ctx.position.symbol}"
    cache_data = _load_cache(cache_path)
    if cache_key in cache_data:
        cached = cache_data[cache_key]
        tel = {
            **cached["telemetry"],
            "key_slot": cached["telemetry"].get("key_slot", "cached"),
            "requests": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "output_text_tokens": 0,
            "est_paid_usd": 0.0,
            "quota_exhausted": False,
            "cache_hit": True,
        }
        return MonitorDecision(**cached["output"]), tel

    pos = ctx.position
    brief = {
        "as_of_date": ctx.as_of_date.isoformat(),
        "symbol": pos.symbol,
        "thesis": pos.thesis,
        "entry_date": pos.entry_date,
        "entry_price": round(pos.entry_price, 2),
        "current_close": round(ctx.current_close, 2),
        "unrealized_pnl_pct": round(((ctx.current_close - pos.entry_price) / pos.entry_price) * 100.0, 2),
        "peak_gain_pct": round(((pos.highest_high - pos.entry_price) / pos.entry_price) * 100.0, 2),
        "days_held": pos.days_held,
        "max_hold_days": pos.max_hold_days,
        "current_stop": pos.current_stop,
        "wake_reason": ctx.wake_reason,
        "day_ret_pct": ctx.day_ret_pct,
        "recent_daily_bars": ctx.recent_daily_bars,
        "nifty_regime": ctx.nifty_regime,
        "headlines": ctx.headlines,
    }
    prompt = f"Review this open swing position:\n{json.dumps(brief, separators=(',', ':'))}"

    output, tel, err = _run_with_failover(
        output_type=MonitorDecision,
        instructions=_MONITOR_INSTRUCTIONS,
        prompt=prompt,
        primary_model=primary_model,
    )
    if output is not None:
        if cache_path is not None:
            cache_data[cache_key] = {"output": output.model_dump(), "telemetry": tel}
            _save_cache(cache_path, cache_data)
        return output, tel

    return (
        MonitorDecision(
            action="HOLD",
            new_stop_pct_below_close=None,
            rationale=f"Fallback hold ({err})",
        ),
        tel,
    )


class NewsRedFlagVerdict(BaseModel):
    """Live entry-only severe negative catalyst check."""

    status: Literal["CLEAR", "RED_FLAG"]
    reason: str


_NEWSGUARD_INSTRUCTIONS = (
    "You are a strict financial news risk filter for an NSE equity swing trade. "
    "Flag RED_FLAG ONLY for severe company-specific negative catalysts: SEBI action, "
    "fraud/audit probe, severe earnings crash, credit downgrade, sudden dilutive equity raise, "
    "or major plant/business halt. Routine price noise, market commentary, or price-target "
    "forecasts MUST return CLEAR. Keep reason to 1 crisp sentence."
)


def run_news_red_flag_check(
    symbol: str,
    headlines: list[dict[str, str]],
    primary_model: str | None = None,
) -> tuple[NewsRedFlagVerdict, dict[str, Any]]:
    """Run single-shot NewsGuard check; defaults to CLEAR if empty or API unavailable."""
    if not headlines:
        return (
            NewsRedFlagVerdict(status="CLEAR", reason="No recent headlines; cleared."),
            {
                "model_name": "NONE",
                "key_slot": "NONE",
                "requests": 0,
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "output_text_tokens": 0,
                "est_paid_usd": 0.0,
                "fallback_triggered": False,
                "quota_exhausted": False,
                "cache_hit": False,
            },
        )

    payload = {"symbol": symbol, "headlines": headlines[:5]}
    prompt = f"Evaluate these recent headlines for {symbol}:\n{json.dumps(payload, separators=(',', ':'))}"
    output, tel, _ = _run_with_failover(
        output_type=NewsRedFlagVerdict,
        instructions=_NEWSGUARD_INSTRUCTIONS,
        prompt=prompt,
        primary_model=primary_model,
    )
    if output is not None:
        return output, tel

    return (
        NewsRedFlagVerdict(status="CLEAR", reason="NewsGuard unavailable; defaulted to CLEAR"),
        tel,
    )


def ping_keys(model_name: str = "gemini-3.1-flash-lite") -> None:
    """Ping each configured API key with a 5-word prompt and print OK / ERROR status."""
    keys = load_api_keys()
    clean_model = _strip_google_prefix(model_name)
    print(f"Pinging {len(keys)} configured key(s) on {clean_model}:")
    if not keys:
        print("  (no GOOGLE_API_KEY entries found)")
        return
    for key_label, key_val in keys:
        try:
            res = _execute_slot(
                model_name=clean_model,
                api_key=key_val,
                output_type=str,
                instructions="Reply with OK only.",
                prompt="Reply with OK",
            )
            print(f"  {key_label} -> OK ({str(res.output).strip()[:20]})")
        except Exception as exc:
            print(f"  {key_label} -> ERROR ({extract_root_error(exc)})")


def main() -> None:
    """CLI entrypoint for key health check."""
    parser = argparse.ArgumentParser(description="Hybrid Swing Agents CLI")
    parser.add_argument("--ping-keys", action="store_true", help="Ping all configured Gemini keys.")
    parser.add_argument("--model", default="gemini-3.1-flash-lite", help="Model for --ping-keys.")
    args = parser.parse_args()
    if args.ping_keys:
        ping_keys(model_name=args.model)


if __name__ == "__main__":
    main()
