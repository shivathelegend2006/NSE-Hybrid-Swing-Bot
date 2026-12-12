# NSE Hybrid Swing Bot (`V2_LOW_CHURN_RUNNER` + Live `NewsGuard`)

A modular, fault-isolated NSE equity paper-trading sandbox built in Python with realistic 2026 Indian Delivery transaction costs (STT, stamp duty, exchange/SEBI fees, 18% GST, and flat ₹9 + GST DP charges), a pure-Python **V2_LOW_CHURN_RUNNER** momentum engine, an entry-only Gemini **NewsGuard** catalyst filter, and automated **GitHub Actions + GitHub Pages** live tracking.

---

## Architecture

- **Pure-Python Core (Zero LLM Imports):**
  - [paper_broker.py](paper_broker.py) — 1x cash-only, long-only paper wallet with exact 2026 NSE Intraday/Delivery tax math, adverse slippage (`0.05%`), and SQLite persistence (`hybrid_ledger.db`).
  - [risk_guard.py](risk_guard.py) — Deterministic pre-trade brakes (no shorting, mandatory stop-loss, daily ₹100 loss lockout, max trades/day, strict 1x cash cap).
  - [hybrid_swing/data_loader.py](hybrid_swing/data_loader.py) — Nifty 200 constituent screening (`₹10–₹160`, `>= ₹25 Cr` daily turnover) and point-in-time feature engine (Nifty 50 20/50 EMA regime, stock RSI-14, 20d relative strength).
  - [hybrid_swing/position_engine.py](hybrid_swing/position_engine.py) — `V2_LOW_CHURN_RUNNER` uncapped 2-stage trailing ratchet (`7.5%` initial SL, Stage 1 at `+10%` locking `+2.0%` floor / `5.0%` trail, Stage 2 at `+20%` / `3.0%` trail, `40d` max hold, `3d` cooldown).
  - [hybrid_swing/news_feed.py](hybrid_swing/news_feed.py) — Live Google News RSS + `yfinance` headline fetcher (used only in live mode).
  - [hybrid_swing/dashboard_export.py](hybrid_swing/dashboard_export.py) — Exports `docs/dashboard_data.json` with live **"If I Square Off Today"** net pocket profit and exact breakeven sell price.
- **Entry-Only AI Guardrail:**
  - [hybrid_swing/agents.py](hybrid_swing/agents.py) — `run_news_red_flag_check` (single-shot PydanticAI + multi-key `GoogleModel` failover) checks live headlines ONLY when flat and entering a new stock, skipping severe negative catalysts (`RED_FLAG`) while defaulting safely to `CLEAR` on empty news or API errors. **Zero LLM calls while holding** so winners are never cut early.

---

## Empirical Benchmark Results (2025 Out-of-Sample & 2026 YTD)

Tested on ₹1,000 starting capital (1x cash, full 2026 NSE Delivery taxes + ₹9 + GST DP fee per exit):

### 2026 Full-Year Comparison (`2026-01-01` to `2026-12-11`)
| Variant | End Equity | Net P&L | Net % | Charges | Trades | Win % | Max DD % | Avg ₹/Mo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NIFTY50_BUY_HOLD` | ₹991.40 | -₹8.60 | -0.86% | ₹0.00 | 0 | 0.0% | -15.56% | -₹0.72 |
| `V0_BASELINE` | ₹1,105.72 | +₹105.72 | +10.57% | ₹192.75 | 15 | 46.7% | -25.98% | +₹8.81 |
| `V1_FULL_CASH` | ₹1,245.33 | +₹245.33 | +24.53% | ₹192.95 | 15 | 60.0% | -23.46% | +₹20.44 |
| **`V2_LOW_CHURN_RUNNER`** | **₹1,638.25** | **+₹638.25** | **+63.82%** | **₹91.12** | **7** | **71.4%** | **-10.25%** | **+₹53.19** |
| `V3_CHASE_100_MO` | ₹1,261.62 | +₹261.62 | +26.16% | ₹115.86 | 9 | 55.6% | -22.44% | +₹21.80 |

### 2025 Out-of-Sample Reality Check (`2025-01-01` to `2025-12-31`)
| Variant | End Equity | Net P&L | Net % | Charges | Trades | Win % | Max DD % | Avg ₹/Mo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NIFTY50_BUY_HOLD` | ₹1,100.52 | +₹100.52 | +10.05% | ₹0.00 | 0 | 100.0% | -8.71% | +₹8.38 |
| `V0_BASELINE` | ₹753.97 | -₹246.03 | -24.60% | ₹230.40 | 18 | 50.0% | -27.59% | -₹20.50 |
| `V1_FULL_CASH` | ₹690.72 | -₹309.28 | -30.93% | ₹230.36 | 18 | 50.0% | -33.20% | -₹25.77 |
| **`V2_LOW_CHURN_RUNNER`** | **₹1,114.50** | **+₹114.50** | **+11.45%** | **₹115.55** | **9** | **66.7%** | **-16.72%** | **+₹9.54** |
| `V3_CHASE_100_MO` | ₹499.58 | -₹500.42 | -50.04% | ₹149.13 | 12 | 33.3% | -53.26% | -₹41.70 |

### LLM-vs-Math Finding & Capital Scaling Proof
- **Why Entry-Only `NewsGuard`:** Full-year 2026 agent backtests showed that letting an LLM micro-manage exits (`EventMonitor` tightening stops / early exits) capped multi-week winners (`Avg Win ₹15.90` vs. `₹88.59` for pure math). Keeping exits 100% deterministic in `V2_LOW_CHURN_RUNNER` and using Gemini strictly for entry-only `NewsGuard` combines uncapped upside with catalyst protection.
- **Capital Scaling (`V2_LOW_CHURN_RUNNER`, 2026):**

| Capital | Gross % | Charges (% Cap) | Net % | Net P&L | Avg ₹/Mo |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ₹1,000 | +82.85% | 9.11% | +63.82% | +₹638.25 | +₹53.19 |
| ₹5,000 | +90.05% | 3.46% | +75.31% | +₹3,765.39 | +₹313.78 |
| ₹10,000 | +91.02% | 2.73% | +76.93% | +₹7,693.18 | +₹641.10 |

---

## Setup & Cloud Automation

1. **Local Setup:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\pytest.exe -v
   .venv\Scripts\python.exe -m hybrid_swing.live_runner --dry-run-once
   ```
2. **GitHub Actions + Pages:**
   - Add repository secrets: `GOOGLE_API_KEY`, optional `GOOGLE_API_KEY_2`, and optional `NTFY_TOPIC`.
   - Enable **GitHub Pages** (`Source: GitHub Actions`) in repository settings.
   - Trigger `.github/workflows/daily_swing.yml` via `workflow_dispatch` (e.g., at 4:00 PM IST via Google Apps Script or manually from the Actions tab).
