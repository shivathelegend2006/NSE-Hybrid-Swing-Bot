"""Offline unit tests for hybrid_swing package (zero network or Gemini calls)."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hybrid_swing.agents as agents_mod
import hybrid_swing.backtest as backtest_mod
import hybrid_swing.live_runner as live_runner_mod
from hybrid_swing.agents import (
    EntryScoutContext,
    MonitorContext,
    MonitorDecision,
    NewsRedFlagVerdict,
    SwingEntryPlan,
    build_interleaved_slots,
    load_api_keys,
    reset_exhausted_slots,
    run_entry_scout,
    run_event_monitor,
)
from hybrid_swing.backtest import run_hybrid_backtest
from hybrid_swing.dashboard_export import compute_square_off_now
from hybrid_swing.data_loader import compute_point_in_time_features, filter_top5_swing_candidates
from hybrid_swing.position_engine import ActiveSwingPosition, evaluate_daily_bar
from paper_broker import calculate_equity_charges


def test_point_in_time_isolation_excludes_future_dates() -> None:
    """compute_point_in_time_features must never see rows after as_of_date."""
    dates = pd.date_range("2026-01-01", periods=5, freq="B")
    nifty_df = pd.DataFrame(
        {"Open": 25000.0, "High": 25100.0, "Low": 24900.0, "Close": [25000, 25100, 25200, 25300, 29999], "Volume": 1000},
        index=dates,
    )
    stock_df = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": [100.0, 101.0, 102.0, 103.0, 199.0], "Volume": 5000},
        index=dates,
    )

    feats = compute_point_in_time_features({"YESBANK.NS": stock_df}, nifty_df, dates[3].date())
    assert feats["nifty_regime"]["nifty_close"] == 25300.0
    assert len(feats["stocks"]) == 1
    assert feats["stocks"][0]["close"] == 103.0


def test_position_engine_ratchet_and_event_triggers() -> None:
    """Verify stop check before ratchet, Stage 1/2 trails, and SHOCK/WEEKLY/MAX_HOLD triggers."""
    pos = ActiveSwingPosition(
        symbol="PNB.NS",
        entry_date="2026-01-05",
        entry_price=100.0,
        qty=9,
        thesis="Base breakout",
        initial_stop=94.0,
        current_stop=94.0,
        expected_target_pct=0.12,
        max_hold_days=12,
        highest_high=100.0,
    )

    # Day 1: +6.5% peak -> Stage 1 activates (floor 101.50, 3.5% trail behind 106.5 = 102.77) + SHOCK_MOVE
    ev1 = evaluate_daily_bar(pos, {"Open": 100.5, "High": 106.5, "Low": 100.0, "Close": 105.0, "PrevClose": 100.0})
    assert pos.stage == 1
    assert pos.current_stop == pytest.approx(round(106.5 * 0.965, 2))
    assert ev1["action"] == "WAKE_MONITOR"
    assert ev1["wake_reason"] == "SHOCK_MOVE"
    pos.last_ai_check_day = pos.days_held

    # Day 2: +13% peak -> Stage 2 activates (2% trail behind 113.0 = 110.74)
    ev2 = evaluate_daily_bar(pos, {"Open": 105.0, "High": 113.0, "Low": 104.0, "Close": 108.0, "PrevClose": 105.0})
    assert pos.stage == 2
    assert pos.current_stop == pytest.approx(round(113.0 * 0.98, 2))
    assert ev2["action"] == "HOLD"

    # Days 3..6: quiet hold until 5 days since last check -> WEEKLY_CHECKIN
    for _ in range(3):
        evaluate_daily_bar(pos, {"Open": 111.5, "High": 112.0, "Low": 111.0, "Close": 111.5, "PrevClose": 111.5})
    ev6 = evaluate_daily_bar(pos, {"Open": 111.5, "High": 112.0, "Low": 111.0, "Close": 111.5, "PrevClose": 111.5})
    assert ev6["action"] == "WAKE_MONITOR"
    assert ev6["wake_reason"] == "WEEKLY_CHECKIN"

    # Pullback hits Stage 2 trailing stop -> EXIT at TRAIL_STAGE2
    ev7 = evaluate_daily_bar(pos, {"Open": 110.9, "High": 111.0, "Low": 109.5, "Close": 110.0, "PrevClose": 111.5})
    assert ev7["action"] == "EXIT"
    assert ev7["reason"] == "TRAIL_STAGE2"
    assert ev7["price"] == pytest.approx(round(113.0 * 0.98, 2))


def test_agent_validators_and_safe_fallbacks(monkeypatch) -> None:
    """Verify Pydantic validators and safe fallbacks on simulated API errors."""
    with pytest.raises(ValidationError):
        SwingEntryPlan(action="BUY", symbol=None, conviction=80, thesis="Missing symbol.")
    with pytest.raises(ValidationError):
        MonitorDecision(action="TIGHTEN_STOP", new_stop_pct_below_close=None, rationale="Missing pct.")

    def _boom(*args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE")

    reset_exhausted_slots()
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-1")
    monkeypatch.setattr(agents_mod, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(agents_mod, "_execute_slot", _boom)
    monkeypatch.setattr(agents_mod.time, "sleep", lambda _: None)

    plan, s_tel = run_entry_scout(
        EntryScoutContext(as_of_date=date(2026, 2, 1), features={"nifty_regime": {}, "stocks": []})
    )
    assert plan.action == "WAIT_IN_CASH"
    assert s_tel["fallback_triggered"] is True

    pos = ActiveSwingPosition(
        symbol="PNB.NS",
        entry_date="2026-01-05",
        entry_price=100.0,
        qty=9,
        thesis="Test",
        initial_stop=94.0,
        current_stop=94.0,
        expected_target_pct=0.12,
        max_hold_days=22,
        highest_high=102.0,
    )
    dec, m_tel = run_event_monitor(
        MonitorContext(
            as_of_date=date(2026, 2, 1),
            position=pos,
            current_close=101.0,
            wake_reason="WEEKLY_CHECKIN",
            day_ret_pct=0.5,
            recent_daily_bars=[],
            nifty_regime={},
        )
    )
    assert dec.action == "HOLD"
    assert m_tel["fallback_triggered"] is True


def test_hybrid_backtest_offline_mock(tmp_path: Path) -> None:
    """Verify hybrid_swing.backtest runs cleanly end-to-end in --offline-mock mode."""
    cache_dir = tmp_path / "cache_daily"
    cache_dir.mkdir()
    dates = pd.date_range("2025-11-03", "2026-02-27", freq="B")
    n = len(dates)
    nifty_closes = [24000.0 + i * 20.0 for i in range(n)]
    pd.DataFrame(
        {
            "Open": nifty_closes,
            "High": [c + 50 for c in nifty_closes],
            "Low": [c - 50 for c in nifty_closes],
            "Close": nifty_closes,
            "Volume": 1000000,
        },
        index=dates,
    ).to_csv(cache_dir / "NIFTY50.csv")

    stock_closes = [80.0 + i * 0.25 for i in range(n)]
    pd.DataFrame(
        {
            "Open": stock_closes,
            "High": [c + 1.0 for c in stock_closes],
            "Low": [c - 0.5 for c in stock_closes],
            "Close": stock_closes,
            "Volume": 500000,
        },
        index=dates,
    ).to_csv(cache_dir / "YESBANK.NS.csv")

    report_out = tmp_path / "hybrid_report.json"
    payload = run_hybrid_backtest(
        start="2026-01-01",
        capital=1000.0,
        sleep_sec=0.0,
        offline_mock=True,
        cache_dir=cache_dir,
        report_path=report_out,
    )
    assert report_out.exists()
    assert len(payload["lanes"]) == 3
    assert [l["lane"] for l in payload["lanes"]] == [
        "NIFTY50_BUY_HOLD",
        "HYBRID_PURE_MATH",
        "HYBRID_EVENT_AGENT",
    ]


def test_load_api_keys_deduplicates_and_masks(monkeypatch) -> None:
    """load_api_keys must load GOOGLE_API_KEY + GOOGLE_API_KEY_2, deduplicate, and label cleanly."""
    monkeypatch.setattr(agents_mod, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-alpha")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "secret-beta")
    monkeypatch.setenv("GOOGLE_API_KEY_3", "secret-alpha")  # duplicate
    monkeypatch.delenv("GOOGLE_API_KEYS", raising=False)

    keys = load_api_keys()
    assert keys == [("key#1", "secret-alpha"), ("key#2", "secret-beta")]


def test_interleaved_slots_and_exhausted_skip(monkeypatch) -> None:
    """Interleaved slots must try (m1, key#1) -> (m1, key#2) -> (m2, key#1) and skip exhausted."""
    reset_exhausted_slots()
    keys = [("key#1", "k1"), ("key#2", "k2")]
    slots = build_interleaved_slots(primary_model="gemini-3.1-flash-lite", keys=keys)
    assert [(m, k) for m, k, _ in slots[:4]] == [
        ("gemini-3.1-flash-lite", "key#1"),
        ("gemini-3.1-flash-lite", "key#2"),
        ("gemini-3.5-flash-lite", "key#1"),
        ("gemini-3.5-flash-lite", "key#2"),
    ]

    agents_mod._EXHAUSTED_SLOTS.add(("gemini-3.1-flash-lite", "key#1"))
    slots_after = build_interleaved_slots(primary_model="gemini-3.1-flash-lite", keys=keys)
    assert ("gemini-3.1-flash-lite", "key#1") not in [(m, k) for m, k, _ in slots_after]
    assert slots_after[0][:2] == ("gemini-3.1-flash-lite", "key#2")
    reset_exhausted_slots()


def test_circuit_breaker_stops_after_two_quota_failures(tmp_path: Path, monkeypatch) -> None:
    """2-strike circuit breaker must exit cleanly and preserve cache when quota_exhausted=True."""
    cache_dir = tmp_path / "cache_daily"
    cache_dir.mkdir()
    dates = pd.date_range("2025-11-03", "2026-02-27", freq="B")
    n = len(dates)
    nifty_c = [24000.0 + i * 20.0 for i in range(n)]
    stock_c = [80.0 + i * 0.25 + (0.8 if i % 2 == 0 else -0.8) for i in range(n)]
    pd.DataFrame(
        {"Open": nifty_c, "High": [c + 50 for c in nifty_c], "Low": [c - 50 for c in nifty_c], "Close": nifty_c, "Volume": 1000000},
        index=dates,
    ).to_csv(cache_dir / "NIFTY50.csv")
    pd.DataFrame(
        {"Open": stock_c, "High": [c + 1 for c in stock_c], "Low": [c - 1 for c in stock_c], "Close": stock_c, "Volume": 500000},
        index=dates,
    ).to_csv(cache_dir / "YESBANK.NS.csv")

    api_cache = tmp_path / "api_cache.json"
    api_cache.write_text('{"SCOUT|2025-12-31": {"output": {}, "telemetry": {}}}', encoding="utf-8")

    calls = {"n": 0}

    def _quota_fail(*args, **kwargs):
        calls["n"] += 1
        return (
            SwingEntryPlan(action="WAIT_IN_CASH", symbol=None, conviction=0, thesis="429 quota"),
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
        )

    monkeypatch.setattr(backtest_mod, "run_entry_scout", _quota_fail)
    payload = backtest_mod.run_hybrid_backtest(
        start="2026-01-01",
        sleep_sec=0.0,
        offline_mock=False,
        cache_dir=cache_dir,
        api_cache_path=api_cache,
        report_path=None,
    )
    assert calls["n"] == 2
    assert api_cache.exists()
    assert len(payload["lanes"][2]["agent_logs"]) == 2


def test_v2_versioned_cache_key_and_bearish_macro_pre_gate(tmp_path: Path, monkeypatch) -> None:
    """Verify v2 cache keys isolate by model/version and BEARISH regime skips LLM."""
    bear_features = {
        "nifty_regime": {"regime_label": "BEARISH"},
        "stocks": [
            {"symbol": "YESBANK.NS", "above_50ema": True, "rsi_14": 55.0, "close": 20.0, "rel_strength_20d_vs_nifty_pct": 5.0}
        ],
    }
    assert filter_top5_swing_candidates(bear_features) == []

    bull_features = {
        "nifty_regime": {"regime_label": "BULLISH"},
        "stocks": [
            {"symbol": f"S{i}.NS", "above_50ema": True, "rsi_14": 55.0, "close": 50.0, "rel_strength_20d_vs_nifty_pct": float(i)}
            for i in range(7)
        ],
    }
    top5 = filter_top5_swing_candidates(bull_features)
    assert len(top5) == 5
    assert top5[0]["symbol"] == "S6.NS"

    # Versioned cache key check: stale v1 or other-model entries must NOT match v2|gemini-3.1-flash-lite
    api_cache = tmp_path / "api_cache.json"
    api_cache.write_text(
        '{"SCOUT|2026-01-05": {"output": {"action": "WAIT_IN_CASH", "symbol": null, "conviction": 0, "thesis": "stale"}, "telemetry": {"model_name": "gemini-3.5-flash-lite"}}}',
        encoding="utf-8",
    )

    reset_exhausted_slots()
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-1")
    monkeypatch.setattr(agents_mod, "load_dotenv", lambda *a, **k: None)

    class _FakeRes:
        output = SwingEntryPlan(action="BUY", symbol="S6.NS", conviction=80, thesis="Fresh v2 pick.")
        usage = None

    monkeypatch.setattr(agents_mod, "_execute_slot", lambda *a, **k: _FakeRes())

    plan, tel = run_entry_scout(
        EntryScoutContext(as_of_date=date(2026, 1, 5), features=bull_features),
        primary_model="gemini-3.1-flash-lite",
        cache_path=api_cache,
    )
    assert plan.action == "BUY"
    assert plan.symbol == "S6.NS"
    assert tel["cache_hit"] is False
    saved = agents_mod._load_cache(api_cache)
    assert "v2|gemini-3.1-flash-lite|entry|2026-01-05" in saved


def test_newsguard_skips_red_flag_and_zero_llm_while_holding(tmp_path: Path, monkeypatch) -> None:
    """NewsGuard must skip RED_FLAG #1 pick, buy #2 CLEAR, and never call LLM while holding."""
    dates = pd.date_range("2025-10-01", "2026-02-27", freq="B")
    n = len(dates)
    nifty_c = [24000.0 + i * 20.0 for i in range(n)]
    nifty_df = pd.DataFrame(
        {"Open": nifty_c, "High": [c + 50 for c in nifty_c], "Low": [c - 50 for c in nifty_c], "Close": nifty_c, "Volume": 1000000},
        index=dates,
    )
    # Stock 1 has higher RS than Stock 2, both above 20/50 EMA with RSI in 45-68.
    s1_c = [50.0 + i * 0.30 + (0.9 if i % 2 == 0 else -0.9) for i in range(n)]
    s2_c = [80.0 + i * 0.25 + (0.8 if i % 2 == 0 else -0.8) for i in range(n)]
    symbol_dfs = {
        "REDFLAG.NS": pd.DataFrame(
            {"Open": s1_c, "High": [c + 1 for c in s1_c], "Low": [c - 1 for c in s1_c], "Close": s1_c, "Volume": 500000},
            index=dates,
        ),
        "CLEAR.NS": pd.DataFrame(
            {"Open": s2_c, "High": [c + 1 for c in s2_c], "Low": [c - 1 for c in s2_c], "Close": s2_c, "Volume": 500000},
            index=dates,
        ),
    }

    monkeypatch.setattr(
        live_runner_mod,
        "fetch_live_headlines",
        lambda sym, max_items=5: [{"title": f"{sym} headline", "published": "today"}],
    )

    news_calls: list[str] = []

    def _fake_newsguard(sym, headlines, primary_model=None):
        news_calls.append(sym)
        if sym == "REDFLAG.NS":
            return NewsRedFlagVerdict(status="RED_FLAG", reason="SEBI probe."), {"model_name": "mock", "key_slot": "key#1"}
        return NewsRedFlagVerdict(status="CLEAR", reason="Routine news."), {"model_name": "mock", "key_slot": "key#1"}

    monkeypatch.setattr(live_runner_mod, "run_news_red_flag_check", _fake_newsguard)

    state_file = tmp_path / "state.json"
    db_file = tmp_path / "ledger.db"
    dash_file = tmp_path / "dash.json"

    res1 = live_runner_mod.run_cycle(
        symbol_dfs=symbol_dfs,
        nifty_df=nifty_df,
        capital=1000.0,
        dry_run=False,
        state_path=state_file,
        db_path=db_file,
        dashboard_path=dash_file,
    )
    assert news_calls == ["REDFLAG.NS", "CLEAR.NS"]
    assert res1["active_position"].symbol == "CLEAR.NS"

    # Next cycle while holding: NewsGuard must NOT be called (ZERO LLM calls while holding).
    news_calls.clear()
    # Force a new date by appending 1 bar
    next_day = dates[-1] + pd.tseries.offsets.BDay(1)
    nifty_df.loc[next_day] = [nifty_c[-1], nifty_c[-1] + 50, nifty_c[-1] - 50, nifty_c[-1] + 10, 1000000]
    for sym in symbol_dfs:
        last_c = float(symbol_dfs[sym]["Close"].iloc[-1])
        symbol_dfs[sym].loc[next_day] = [last_c, last_c + 1, last_c - 0.5, last_c + 0.5, 500000]

    live_runner_mod.run_cycle(
        symbol_dfs=symbol_dfs,
        nifty_df=nifty_df,
        capital=1000.0,
        dry_run=False,
        state_path=state_file,
        db_path=db_file,
        dashboard_path=dash_file,
    )
    assert news_calls == []


def test_dashboard_export_square_off_and_breakeven() -> None:
    """dashboard_export must compute exact net_profit_if_squared_off and breakeven_sell_price."""
    pos = ActiveSwingPosition(
        symbol="SUZLON.NS",
        entry_date="2026-12-01",
        entry_price=50.0,
        qty=18,
        thesis="Test",
        initial_stop=46.25,
        current_stop=46.25,
        expected_target_pct=0.20,
        max_hold_days=40,
        highest_high=55.0,
        stage=0,
        days_held=5,
    )
    sq = compute_square_off_now(pos, ltp=55.0, slippage_pct=0.0005)
    exit_fill = 55.0 * (1.0 - 0.0005)
    cb = calculate_equity_charges(buy_value=50.0 * 18, sell_value=exit_fill * 18, is_delivery=True)
    expected_net = round(((exit_fill - 50.0) * 18) - cb.total_charges, 2)

    assert sq["est_delivery_charges"] == pytest.approx(cb.total_charges)
    assert sq["net_profit_if_squared_off"] == pytest.approx(expected_net)
    assert sq["breakeven_sell_price"] > 50.0

    # Selling at breakeven_sell_price yields >= 0 net profit
    be_sq = compute_square_off_now(pos, ltp=sq["breakeven_sell_price"], slippage_pct=0.0005)
    assert be_sq["net_profit_if_squared_off"] >= 0.0
    assert be_sq["net_profit_if_squared_off"] < 1.0


def test_compute_features_sets_above_20ema_and_v2_filter_matches() -> None:
    """compute_point_in_time_features must populate above_20ema and V2 filter must match qualifying stock."""
    dates = pd.date_range("2025-10-01", "2026-02-27", freq="B")
    n = len(dates)
    nifty_c = [24000.0 + i * 20.0 for i in range(n)]
    nifty_df = pd.DataFrame(
        {"Open": nifty_c, "High": [c + 50 for c in nifty_c], "Low": [c - 50 for c in nifty_c], "Close": nifty_c, "Volume": 1000000},
        index=dates,
    )
    stock_c = [120.0 + i * 0.25 + (0.8 if i % 2 == 0 else -0.8) for i in range(n)]
    stock_df = pd.DataFrame(
        {"Open": stock_c, "High": [c + 1 for c in stock_c], "Low": [c - 1 for c in stock_c], "Close": stock_c, "Volume": 500000},
        index=dates,
    )

    feats = compute_point_in_time_features({"PNB.NS": stock_df}, nifty_df, dates[-1].date())
    assert len(feats["stocks"]) == 1
    assert feats["stocks"][0]["above_20ema"] is True
    matched = live_runner_mod.filter_v2_candidates(feats)
    assert len(matched) == 1
    assert matched[0]["symbol"] == "PNB.NS"
