# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

"Hisse Avcısı" — a Streamlit financial analysis / AI trading research platform covering BIST (Borsa İstanbul), US equities and crypto. UI text, comments and most identifiers' docstrings are in **Turkish**; keep new UI strings in Turkish to match. Windows-first (PowerShell, `BASLAT.bat`, Python ≥3.10). Outputs are educational, not investment advice.

## Commands

```powershell
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1   # main app (BASLAT.bat does install + this)
python extension_server.py                       # Flask bridge for chrome_extension/ on http://127.0.0.1:5000
python financial_mcp.py list                     # Financial Datasets MCP client CLI (needs `mcp` pkg, not in requirements.txt)
python financial_mcp.py get_stock_price --args '{"ticker":"AAPL"}'
```

There is no pytest suite, linter or build. "Tests" are standalone scripts that print PASS/FAIL — run them individually:

- `python full_system_test.py` / `python test_new_integrations.py` — exercise the `advanced_finai_engine` classes with synthetic data (offline, fast).
- `python test_new_features.py` — RAG/debate features from `ai-hedge-fund-main/src` (skips with warnings if deps missing).
- `python quick_test.py` — `BacktestEngine` on live yfinance data.
- `python reliability_test.py` — ML accuracy + backtest across crisis periods (Covid 2020, Bear 2022); network-heavy, writes `reliability_report.csv`.
- `python dup_check.py` — AST report of duplicated/legacy functions across the core modules.

`git` is not on PATH in this environment.

## Architecture

**`app.py`** (~3000 lines) is a single Streamlit script. A sidebar `st.sidebar.radio` selects a "mode", and the file is one big `if mode == ... / elif mode == ...` chain (Bireysel Hisse Analizi with 9 tabs, Quant-AI, Backtest, Screener, Markowitz, Makro, Paper Trading/CCXT bot, Quantstats). The Telegram and Chrome-extension modes were removed on 2026-12-08. Heavy/optional modules are imported lazily inside branches, and per-tab work is guarded by `st.session_state` flags (`run_analysis`, `active_ticker`, `tab_loaded`). At startup it loads `.env`, maps `FINBERT_OFFLINE_ONLY` → `TRANSFORMERS_OFFLINE`/`HF_HUB_OFFLINE`, and appends vendored repos to `sys.path`.

Core modules (repo root):
- **`stock_analyzer.py`** — data layer + ML. `fetch_data` (yfinance; retries and auto-appends `.IS` for BIST when a bare symbol returns nothing; returns `(df, resolved_ticker)`), `calculate_technical_indicators`, `add_relative_strength` (vs SPY / XU100 / BTC-USD), `train_ml_model` (RF + ExtraTrees + optional LightGBM ensemble, `TimeSeriesSplit` walk-forward; returns `(up_prob, acc)`, or with `return_details=True` a dict with the naive-baseline accuracy, base rate and isotonic-calibrated probability — the app trains it on 5y data), screeners (US via finviz, BIST, TEFAS), FinBERT sentiment, news scrapers. `detect_market_type()` returns `'us' | 'bist' | 'crypto'` and drives per-market defaults (`_MARKET_DEFAULTS`). Functions are decorated with `st.cache_data` / `st.cache_resource`, so this module imports Streamlit even when used from scripts.
- **`quant_ai_engine.py`** — `run_quant_ai_analysis(df, sentiment_score)`: rule-based strategies (from *151 Trading Strategies*, plus ASO, WaveTrend, adaptive MACD, etc.) synthesized into a fixed JSON-like dict schema documented in the module docstring. Pure numpy/pandas.
- **`backtest_engine.py`** — `BacktestEngine` class and `run_vectorized_backtest` (0.1% commission, slippage included; Sharpe, alpha, max drawdown, buy-and-hold).
- **`ai_integrations.py`** — façade for every AI feature. Each `run_*` function catches all exceptions and returns an error string/dict rather than raising, so the UI degrades gracefully; preserve this contract. Two generations coexist:
  - *Legacy* functions that import from vendored repos at call time by appending to `sys.path`: Kronos (`Kronos-master`, HF models `NeoQuasar/Kronos-*`, loaded once per process in `_get_kronos_predictor`), TradingAgents (`TradingAgents-main`, LangGraph; LLM chosen by `LLM_PROVIDER` / `LLM_MODEL_NAME`). The ai-hedge-fund CLI, multi-agent debate and RAG bridges were removed (the current `ai-hedge-fund-main` has no `src/`).
  - *New* wrappers (`run_legendary_investors_analysis`, `run_bull_bear_debate_analysis`, `run_finrobot_*`, `run_freqtrade_smart_stops`, `run_berkshire_moat_analysis`, `run_finrl_regime_detection`) that delegate to self-contained classes in **`advanced_finai_engine.py`** (no external repo or LLM required).
  - `run_financial_mcp_query` runs the async `financial_mcp.call_financial_tool` in a fresh event loop on a worker thread to avoid clashing with Streamlit's loop.
- **`intraday_strategy_engine.py`** — `IntradayMomentumEngine` used by the bot/paper-trading mode.
- **`day_trade_toolkit.py`** (pure logic, no Streamlit) + **`day_trade_ui.py`** (`render_day_trade_desk(show_fig)`) — the "Gün İçi İşlem Masası (ORB)" tab of the bot mode. Because Yahoo data is ~15 min delayed, plans are pending orders the user places in Midas before the breakout: buy = stop limit emri (trigger one BIST tick above the OR high, limit = trigger + N ticks; `tick_size`/`round_tick` follow BIST price steps), sell = kâr al / zarar durdur, flat with piyasa emri at 17:50. Contents: opening-range-breakout scan (BIST 10:00–18:00 / US sessions, 5-minute Yahoo bars), plan + position sizing, risk gate (`check_order` → Geçti/Kaldı), Monte Carlo "Zaman Makinesi", ORB backtest, and a paper journal in `day_trade_journal.json` (gitignored). Ideas from Jakeschincariol/day-trader-skill (MIT), rewritten. It never sends orders to a broker.
- **`extension_server.py` + `chrome_extension/`** — no longer linked from the app (mode removed); still on disk. Flask API; the extension posts scraped prices to `/api/update` (→ `extension_data.json`) and polls `/api/pending_orders` (→ `pending_orders.json`) to execute orders in a broker web UI (Midas; `.IS` suffix stripped).

### Vendored third-party code

Directories ending in `-main` / `-master` are copies of upstream open-source projects, imported via `sys.path` manipulation rather than installed:
- Actively imported: `Kronos-master`, `TradingAgents-main`, `tradingview-mcp-main/src` (backtest service), `trade/Dashboard123-main/Dashboard123-main` (provides the `components` package: `components.lightweight_chart` — the main TradingView chart, must not break; Streamlit is pinned to 1.58 for it — and `components.macro_dashboard`, whose private `_render_*_tab` functions app.py calls one section at a time), `trade/polymarket-paper-trader-main/...`.
- Reference only (not imported): `borsa için yeni araçlar/` (FinRL, FinRobot, freqtrade, ai-berkshire, etc. — their ideas were reimplemented in `advanced_finai_engine.py`), `_backup_old_versions/`, `lightweight-charts-master`, `awesome-ai-for-economists-main`, most of `trade/`.

Avoid editing vendored code unless the change is specifically about that integration; when searching, scope Grep/Glob to root `*.py` files or the relevant vendored path, since these trees are large.

`Average Sentiment Oscillator/` holds the original Matriks formula (`.txt`, `.mib`) that the ASO implementations in `stock_analyzer.py` / `quant_ai_engine.py` port.

### UI conventions (since 2026-12-08)

- No emoji anywhere in UI text or in strings the core modules return (the user asked for a plain, "not AI-generated" look). Use words such as "Geçti"/"Kaldı" instead of icons.
- Visual system: `.streamlit/config.toml` `[theme]` plus one global `<style>` block right after `st.set_page_config` in app.py. The palette matches the chart's fixed `#0E1117` background: up `#26A69A`, down `#EF5350`, accent `#D9A441`. Reuse its classes (`.card`, `.hero`, `.label`, `.quant-*`, `.bt-*`) instead of adding inline gradients or per-mode `<style>` blocks.
- `st.error` / `st.success` / `st.warning` render as neutral cards with a colored left edge, so they are fine for bearish/bullish notes.
- Render Plotly figures with `show_fig(fig)`, not `st.plotly_chart`. It writes Turkish month names on date axes.
- Honest numbers: compare ML accuracy with the naive baseline (`baseline_accuracy`), never with 50%; only call a value a probability if it is calibrated; show backtests next to buy-and-hold, the probabilistic Sharpe (`psr_pct`, `psr_vs_bnh_pct`) and, for BIST, USD-based returns (`usdtry_change`). Quant-AI `confidence_score` is a vote share, shown as "Uzlaşı Skoru".
- With `st.metric`, put the sign first in the delta (`f"{x:+.1f}%"`, not `f"%{x:+.1f}"`), or Streamlit shows the wrong arrow. Use `delta_color="off"` for non-directional deltas.

## Configuration

`.env` (template: `.env.example`): `FRED_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GOOGLE_API_KEY`, `LLM_PROVIDER` (DeepSeek/Google/OpenAI/ollama), `LLM_MODEL_NAME`, `FINANCIAL_DATASETS_API_KEY`, `FINANCIAL_DATASETS_URL`, `FINBERT_OFFLINE_ONLY`, optional `FINBERT_MODEL_NAME` / `FINBERT_LOCAL_PATH`. `.streamlit/config.toml` pins the server to 127.0.0.1:8501. `BASLAT.bat` optionally fronts Streamlit with `nginx\nginx.exe` (HTTPS on localhost) if that folder exists.

Test scripts reconfigure `sys.stdout` to UTF-8 on Windows; do the same in new scripts that print Turkish characters or emoji.
