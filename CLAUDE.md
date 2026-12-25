# CLAUDE.md

"Hisse Avcısı" — a Streamlit financial analysis / AI trading research platform for BIST (Borsa İstanbul), US equities and crypto. UI text and comments are in **Turkish**; keep new UI strings in Turkish. Windows-first (PowerShell, `BASLAT.bat`, Python ≥3.10). Outputs are educational, not investment advice.

## Commands

Use `py`; on this machine `python` is the Microsoft Store stub and fails.

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1   # main app (BASLAT.bat does install + this)
py extension_server.py                       # Flask bridge for chrome_extension/ on http://127.0.0.1:5000
py financial_mcp.py list                     # Financial Datasets MCP client CLI (needs `mcp` pkg, not in requirements.txt)
py financial_mcp.py get_stock_prices --args '{"ticker":"AAPL","dataset":"snapshot"}'   # account had no credit on 2026-12-22
```

There is no pytest suite, linter or build. Tests are standalone scripts that print PASS/FAIL; run them individually:

| Script | Covers |
|---|---|
| `full_system_test.py` | Offline, fast. `advanced_finai_engine`; TEST 8 leverage accounting, TEST 9 backtest = live signal, TEST 10 `price_guard`, TEST 12 strategy and momentum test tools |
| `test_new_integrations.py` | Offline, fast. `advanced_finai_engine` classes |
| `gercek_para_testi.py` | Offline. Real-money safety: fundamentals units, visible errors, risk metrics, `real_money_gate`, order bridge authentication. Run after touching any of these |
| `test_new_features.py` | Kronos + sentiment bridge |
| `quick_test.py` | `BacktestEngine` on live yfinance data |
| `sistem_testi.py` | Network-heavy. Look-ahead, ML, Quant-AI, Kronos, ORB on 25 BIST stocks. Its `simule()` is a fast copy of the `BacktestEngine` rules; change both together |
| `momentum_testi.py` | Top-5 momentum basket vs. luck on ~130 BIST stocks |
| `abd_testi.py` | Published rules on US data; reuses `momentum_testi.calistir` |
| `reliability_test.py` | Network-heavy. ML + backtest across crisis periods; writes `reliability_report.csv` |
| `dup_check.py` | Report of duplicated/legacy functions |

`sistem_testi`, `momentum_testi` and `abd_testi` have a `.bat` launcher and a `*_sonuc.txt` with the latest results. As of 2026-12-22 the BIST momentum basket failed all 6 criteria, so it must not be added as a signal, and no US index rule showed a lasting edge (200-day trend and 12-month momentum only cut drawdowns). Pass criteria were fixed before seeing results; do not loosen them.

Test scripts reconfigure `sys.stdout` to UTF-8 on Windows; do the same in new scripts that print Turkish characters.

## Architecture

**`app.py`** is a single Streamlit script: a sidebar `st.sidebar.radio` selects a "mode" and the file is one big `if mode == ... / elif mode == ...` chain. Heavy/optional modules (Kronos, TradingAgents, FinBERT) are imported lazily and load only on button press. Per-tab work is guarded by `st.session_state` flags (`run_analysis`, `active_ticker`, `tab_loaded`). At startup it loads `.env`, maps `FINBERT_OFFLINE_ONLY` → `TRANSFORMERS_OFFLINE`/`HF_HUB_OFFLINE`, and appends vendored repos to `sys.path`.

Core modules (repo root):
- **`stock_analyzer.py`** — data layer, ML, screeners, FinBERT sentiment, news. `fetch_data` returns `(df, resolved_ticker)` and auto-appends `.IS` for BIST. `add_relative_strength` must download the benchmark from the start of `df`; a shorter one leaves NaNs and `train_ml_model` silently drops the RS features. `train_ml_model` returns `(up_prob, acc)`, or with `return_details=True` a dict with the naive baseline, base rate and calibrated probability; the app trains it on 5y data. `detect_market_type()` returns `'us' | 'bist' | 'crypto'` and drives `_MARKET_DEFAULTS`. Imports Streamlit even when used from scripts (cache decorators).
- **`quant_ai_engine.py`** — `run_quant_ai_analysis(df, sentiment_score)`: rule-based votes in a fixed dict schema (see the module docstring). Stop and target must stay on the correct side of the price (BUY: stop < price < target). Pure numpy/pandas.
- **`backtest_engine.py`** — `BacktestEngine`, `run_vectorized_backtest`. Signals come from `quant_ai_engine.quant_ai_history`, which runs the live analysis for each past day; do not write a second, vectorized copy of the votes. Pass more history than the tested window and set `start`. Fill order within a day: SELL/time exit at the open, then intraday stop, then target; no re-entry on an exit day; no entry if the open is already beyond the target or stop.
- **`stratejiler.py`** — published strategies with standard parameters, used by test 7 of `sistem_testi.py`; do not tune them to the data. The app uses only its rate table `TCMB_FAIZ` (add new rate decisions) through `stock_analyzer.cash_returns` (TL: 80% of the policy rate, $: ^IRX).
- **`olcumler.py`** — measured hit rates and returns shown on the ML, Quant-AI and Kronos screens. Update the numbers when `sistem_testi.py` is rerun; never invent one for an unmeasured market.
- **`price_guard.py`** — every price download should pass through `clean_prices(df)`. `fix_jumps(df)` rescales unadjusted splits; BIST only, because it relies on the daily price limit.
- **`ai_integrations.py`** — façade for every AI feature. Each `run_*` function catches all exceptions and returns an error string/dict instead of raising; preserve this contract. Kronos and TradingAgents import from vendored repos at call time; the other wrappers delegate to self-contained classes in **`advanced_finai_engine.py`** (no external repo or LLM). Kronos-mini must be paired with `Kronos-Tokenizer-2k`, not `-base`, and the app always shows `run_kronos_backtest` next to the forecast. `run_financial_mcp_query` runs in a fresh event loop on a worker thread to avoid clashing with Streamlit's loop.
- **`intraday_strategy_engine.py`** — `IntradayMomentumEngine` for the bot/paper-trading mode. Leverage up to 4x; `balance` is equity only, borrowed money is never added to it.
- **`day_trade_toolkit.py`** (pure logic) + **`day_trade_ui.py`** — the "Gün İçi İşlem Masası (ORB)" tab of the bot mode. Yahoo data is ~15 min delayed, so plans are pending orders the user places in Midas before the breakout: buy = stop limit emri (trigger one BIST tick above the OR high, limit = trigger + N ticks), sell = kâr al / zarar durdur, flat with piyasa emri at 17:50. It never sends orders to a broker. The Midas order card is shown only if `real_money_gate` passes (same-settings ORB backtest with ≥30 trades, positive net mean R and t ≥ 2, plus ≥20 closed paper trades in profit). Thresholds are fixed; do not loosen them to make a plan pass. Paper journal: `day_trade_journal.json` (gitignored).
- **`extension_server.py` + `chrome_extension/`** — still on disk but no longer linked from the app. Every route except `/api/status` needs the `X-Token` header (`.extension_token`, gitignored); web-page origins are rejected and orders expire after 10 minutes. The extension only fills the Midas form: it must never click "Emir ver".

### Vendored third-party code

Directories ending in `-main` / `-master` are copies of upstream projects, used through `sys.path`:
- Imported: `Kronos-master`, `TradingAgents-main`, `tradingview-mcp-main/src` (backtest service), `trade/polymarket-paper-trader-main`, and `trade/Dashboard123-main/Dashboard123-main`, which provides `components.lightweight_chart` (the main TradingView chart; must not break, Streamlit is pinned to 1.58 for it) and `components.macro_dashboard` (app.py calls its private `_render_*_tab` functions one section at a time).
- Reference only: `borsa için yeni araçlar/`, `ai-hedge-fund-main`, `_backup_old_versions/`, `lightweight-charts-master`, `awesome-ai-for-economists-main`, most of `trade/`.

Avoid editing vendored code unless the change is specifically about that integration. These trees are large: scope Grep/Glob to root `*.py` files or the relevant vendored path.

`Average Sentiment Oscillator/` holds the original Matriks formula that the ASO implementations in `stock_analyzer.py` / `quant_ai_engine.py` port.

### UI conventions

- No emoji in UI text or in strings the core modules return (the user asked for a plain, "not AI-generated" look). Use words such as "Geçti"/"Kaldı" instead of icons.
- Visual system: `.streamlit/config.toml` `[theme]` plus one global `<style>` block right after `st.set_page_config` in app.py. The palette matches the chart's fixed `#0E1117` background: up `#26A69A`, down `#EF5350`, accent `#D9A441`. Reuse its classes (`.card`, `.hero`, `.label`, `.quant-*`, `.bt-*`) instead of adding inline gradients or per-mode `<style>` blocks.
- `st.error` / `st.success` / `st.warning` render as neutral cards with a colored left edge, so they are fine for bearish/bullish notes.
- Render Plotly figures with `show_fig(fig)`, not `st.plotly_chart`; it writes Turkish month names on date axes.
- With `st.metric`, put the sign first in the delta (`f"{x:+.1f}%"`, not `f"%{x:+.1f}"`), or Streamlit shows the wrong arrow. Use `delta_color="off"` for non-directional deltas.

### Honest numbers

- Compare ML accuracy with the naive baseline (`baseline_accuracy`), never with 50%. Only call a value a probability if it is calibrated. Quant-AI `confidence_score` is a vote share, shown as "Uzlaşı Skoru".
- Show backtests next to buy-and-hold, the probabilistic Sharpe (`psr_pct`, `psr_vs_bnh_pct`) and, for BIST, USD-based returns (`usdtry_change`).
- The box above the single-stock tabs comes from `advanced_finai_engine.summarize_signals`. A forecast that does not beat its naive baseline (ML, Kronos) is listed but not counted. Investor personas are rule scores, never "AL/SAT"; only Buffett, Graham and Lynch vote.
- Never hide a failure behind a neutral value: `get_finbert_sentiment` raises `RuntimeError` on failure and returns score `None` when there is no news; missing fundamentals are "Veri yok", not 0 or "Kaldı".
- Yahoo fundamentals go through `stock_analyzer.normalize_info`. Annual return, Sharpe and Sortino on the report and bot pages come from `performance_metrics` (excess over `cash_returns`).
- Screener scores are uncalibrated. `_validate_champions` tests the top 10 against the naive baseline; never call a score that fails it a signal.

## Configuration

`.env` keys are listed in `.env.example`; `LLM_PROVIDER` is DeepSeek/Google/OpenAI/ollama. Not in the template: `GOOGLE_API_KEY`, and the optional `FINBERT_MODEL_NAME` / `FINBERT_LOCAL_PATH`. `.streamlit/config.toml` pins the server to 127.0.0.1:8501. `BASLAT.bat` optionally fronts Streamlit with `nginx\nginx.exe` (HTTPS on localhost) if that folder exists.
