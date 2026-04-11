# StockSentinel

**Automated stock signal scanner and portfolio monitor with SMS alerts.**

![Python](https://img.shields.io/badge/python-3.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Build](https://img.shields.io/badge/build-passing-brightgreen)
![Paper Trading](https://img.shields.io/badge/default%20mode-paper%20trading-yellow)

---

## What is StockSentinel?

StockSentinel is a Python-based trading intelligence system that monitors a configurable watchlist of stocks, aggregates signals from technical analysis, machine learning anomaly detection, news sentiment, pairs arbitrage, and geopolitical data, then sends actionable SMS alerts via Twilio. A second tool tracks open positions against exit rules and fires sell/trim/add recommendations automatically.

**It is not a trading bot.** It generates scored recommendations. You decide whether to act.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA LAYER                                   │
│  Alpaca WebSocket ──► MarketStreamModule                         │
│  Alpaca REST      ──► HistoricalLoader / PortfolioFeed           │
│  NewsAPI / GDELT / SEC EDGAR / Reddit / SentimentRadar           │
└────────────────────────────┬────────────────────────────────────┘
                             │ TOPIC_TRADE / TOPIC_NEWS_RAW
┌────────────────────────────▼────────────────────────────────────┐
│                     SIGNAL LAYER                                 │
│  VolumeSpikeDetector ─────► TOPIC_ANOMALY                       │
│  MomentumScorer ──────────► TOPIC_MOMENTUM                      │
│  AnomalyDetector (IF+BB) ─► TOPIC_ANOMALY                       │
│  PairsArbitrageScanner ───► TOPIC_ARBITRAGE                     │
│  FinBERTAnalyzer ─────────► TOPIC_NEWS_SIGNAL                   │
└────────────────────────────┬────────────────────────────────────┘
                             │ All signal topics
┌────────────────────────────▼────────────────────────────────────┐
│                  AGGREGATION + CALIBRATION                       │
│  SignalAggregator (90s window, FOMC multiplier, conflict gate)  │
│  IntelAggregator  (rolling 30m sentiment, emergency flag)       │
│  ProbabilityCalibrator  (Platt scaling / isotonic regression)   │
│  KellySizer  (half-Kelly position sizing)                        │
└────────────────────────────┬────────────────────────────────────┘
                             │ TOPIC_CALIBRATION  (score 1–10)
┌────────────────────────────▼────────────────────────────────────┐
│                     ALERT LAYER                                  │
│  AlertManager ──► Twilio SMS  (score ≥ 7 threshold)            │
│                ──► SQLite log (every signal, every action)      │
│                ──► Daily summary @ 4:15 PM ET                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.14 | Fully async architecture throughout |
| **Market data** | [Alpaca API](https://alpaca.markets) | Real-time WebSocket feed + paper/live order execution |
| **NLP sentiment** | [FinBERT](https://huggingface.co/ProsusAI/finbert) via HuggingFace Transformers | Financial domain sentiment (positive / negative / neutral) |
| **ML / calibration** | [scikit-learn](https://scikit-learn.org) | Isolation Forest anomaly detection; Platt Scaling probability calibration |
| **Technical indicators** | [pandas](https://pandas.pydata.org) + [ta](https://technical-analysis-library-in-python.readthedocs.io) | MACD, RSI, Bollinger Bands, Stochastic, OBV, SuperTrend, VWAP |
| **Database** | [SQLAlchemy](https://www.sqlalchemy.org) + SQLite | Signal log, portfolio log, news log, calibration data |
| **SMS alerts** | [Twilio](https://www.twilio.com) | Paper and live alert delivery |
| **News** | [NewsAPI](https://newsapi.org) | 150,000+ news sources; 2-hour rolling article search |
| **Regulatory filings** | [SEC EDGAR](https://efts.sec.gov) | Free 8-K RSS feed + EFTS full-text search |
| **Geopolitical** | [GDELT Project](https://www.gdeltproject.org) | Real-time geopolitical event and tone monitoring |
| **Social sentiment** | [PRAW](https://praw.readthedocs.io) | Reddit post/comment buzz scoring (r/wallstreetbets etc.) |
| **Async core** | asyncio | Event-driven pub/sub `EventBus`; non-blocking I/O throughout |
| **Backtesting** | [Backtrader](https://www.backtrader.com) | Historical signal replay; equity curve, Sharpe, drawdown |
| **Testing** | [pytest](https://pytest.org) + pytest-asyncio | 291 tests (unit + integration) |

---

## Tools

### Tool A — Signal Scanner (`main_scanner.py`)

| Feature | Detail |
|---|---|
| Watchlist | 20 configurable tickers (default: AAPL MSFT NVDA TSLA SPY + 15 more) |
| Volume Breakout | Spike detector vs 5-day rolling baseline; signals new 52-bar highs/lows |
| Momentum Scoring | 7-indicator matrix (MACD, RSI, VWAP, Stochastic, OBV, SuperTrend, BB) across 1m/5m/15m |
| ML Anomaly | Z-score + Isolation Forest + BB/Stochastic majority vote |
| Pairs Arbitrage | ADF cointegration test; z-score entry/exit signals for 4 configured pairs |
| News Sentiment | FinBERT (`ProsusAI/finbert`) or keyword fallback; NewsAPI + SEC 8-K + GDELT |
| Political Tracker | Trump/White House keyword classifier with emergency escalation |
| Social Signals | Reddit (PRAW) buzz score; SentimentRadar mention-count surge detection |
| SMS Alerts | Twilio; 15-min per-ticker cooldown; FOMC ±1-day multiplier |
| Calibration | Logistic regression trained on historical signal outcomes (win/loss) |
| Position Sizing | Half-Kelly by default; configurable multiplier |

### Tool B — Portfolio Monitor (`main_portfolio.py`)

| Feature | Detail |
|---|---|
| Position Tracking | Live positions from Alpaca REST; trailing high, trailing stop, ATR(14) |
| Exit Rules | 7-rule engine: stop-loss, trailing stop, emergency news, profit take, scale-in, stale warning, stop tighten |
| Dynamic Streaming | Market data subscribed only for currently held tickers |
| Action Recommendations | SELL / TRIM / ADD / HOLD / TIGHTEN_STOP with confidence score |
| Manual Positions | `--add-position TICKER ENTRY QTY` for positions entered outside the scanner |
| Portfolio SMS | Immediate alerts on TRIM/SELL; ADD requires score ≥ 6/10 |
| Live Display | 60-second table: Ticker | Entry | Current | P&L% | Days | Stop | Last Alert |

---

## How the Scoring Works

Signals pass through three layers before reaching your phone:

**Layer 1 — Evidence aggregation (90-second window)**  
`SignalAggregator` collects every signal that fires for the same ticker within a rolling 90-second window. Each signal type contributes a weighted score contribution (volume breakout ×1.5, momentum ×0.25 of raw, ML anomaly ×1.0 scaled by methods triggered, news ±1.5). Conflicting LONG/SHORT signals trigger a 40% penalty. FOMC meeting dates apply a 1.2× multiplier.

**Layer 2 — Probability calibration**  
The composite raw score is converted to a true win-rate probability by a `CalibratedClassifierCV` (Platt scaling or isotonic regression) trained on historical signal outcomes from `signals_log`. Before sufficient training data exists, a linear fallback maps the raw score to `[0, 1]`.

**Layer 3 — Score gate and SMS**  
`to_1_10_score(probability)` rounds `probability × 10` to an integer. Only signals at or above `SIGNAL_SCORE_THRESHOLD` (default 7) trigger an SMS. Emergencies bypass all gates.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/yourname/stocksentinel.git
cd stocksentinel

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies (CPU PyTorch — GPU optional)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Configure
cp .env.example .env
# Edit .env with your API keys (see Configuration below)

# 5. Health check — verifies all connections before running
python run_health_check.py --no-sms --quick

# 6. Run Tool A (scanner) — paper mode is the default
python main_scanner.py --no-sms

# 7. Run Tool B (portfolio monitor) in a separate terminal
python main_portfolio.py --no-sms
```

> **Paper mode is always the default.** Pass `--live` explicitly to go live, and ensure `ALPACA_PAPER_TRADING=false` in your `.env`.

---

## CLI Reference

### Tool A — Scanner

```bash
python main_scanner.py [OPTIONS]

  --paper              Paper-trading mode (default)
  --live               Live trading mode — requires ALPACA_PAPER_TRADING=false
  --symbols AAPL,TSLA  Override watchlist for this run
  --no-sms             Print alerts to console; do not call Twilio
  --test-alert         Send one test SMS and exit
  --backtest START END Replay signals: --backtest 2025-01-01 2025-12-31
```

### Tool B — Portfolio Monitor

```bash
python main_portfolio.py [OPTIONS]

  --live                   Live mode (default: paper)
  --no-sms                 Console output only
  --test                   Fetch positions, print recommendations, exit
  --add-position T E Q     Manually track position: --add-position AAPL 185 50
```

### Calibration Pipeline

```bash
python calibration/training_pipeline.py
# Runs all 4 steps: label outcomes → extract features → train → win-rate report
```

### Backtesting

```bash
python backtesting/backtest_runner.py --from 2025-01-01 --to 2025-12-31 --min-score 7
# Outputs: equity_curve.png, backtest_trades.csv, summary statistics
```

---

## Configuration Reference

Copy `.env.example` to `.env` and fill in your values.

| Variable | Required | Default | Description |
|---|---|---|---|
| `ALPACA_API_KEY` | Yes | — | Alpaca API key (paper or live dashboard) |
| `ALPACA_SECRET_KEY` | Yes | — | Alpaca secret key |
| `ALPACA_PAPER_TRADING` | Yes | `true` | **Always start with `true`** |
| `TWILIO_ACCOUNT_SID` | SMS only | — | Twilio account SID |
| `TWILIO_AUTH_TOKEN` | SMS only | — | Twilio auth token |
| `TWILIO_FROM_NUMBER` | SMS only | — | Your Twilio phone number (E.164) |
| `TWILIO_TO_NUMBER` | SMS only | — | Your personal phone number (E.164) |
| `NEWSAPI_KEY` | Recommended | — | [newsapi.org](https://newsapi.org) free tier |
| `HF_TOKEN` | Optional | `""` | HuggingFace token for FinBERT download |
| `USE_FINBERT` | No | `true` | `false` = keyword fallback (faster startup) |
| `REDDIT_CLIENT_ID` | Optional | — | Reddit app client ID (read-only) |
| `REDDIT_CLIENT_SECRET` | Optional | — | Reddit app secret |
| `REDDIT_USER_AGENT` | Optional | — | e.g. `stocksentinel:v1.0 (by /u/yourname)` |
| `SENTIMENTRADAR_KEY` | Optional | — | SentimentRadar API key |
| `SIGNAL_SCORE_THRESHOLD` | No | `7` | Minimum score (1–10) to send SMS |
| `WATCHLIST` | No | 20 tickers | Comma-separated ticker override |
| `KELLY_FRACTION_MULTIPLIER` | No | `0.5` | Half-Kelly (0.5) recommended |
| `STOP_LOSS_PCT` | No | `0.08` | Emergency stop-loss (8%) |
| `TRIM_GAIN_PCT` | No | `0.25` | Trim 50% of position at 25% gain |

---

## API Keys Required

| Service | Purpose | Free Tier | Link |
|---|---|---|---|
| **Alpaca** | Market data + order execution | Yes (paper) | [alpaca.markets](https://alpaca.markets) |
| **Twilio** | SMS alerts | Trial credits | [twilio.com](https://www.twilio.com) |
| **NewsAPI** | News headlines | 100 req/day | [newsapi.org](https://newsapi.org) |
| **HuggingFace** | FinBERT model download | Yes | [huggingface.co](https://huggingface.co) |
| **Reddit** | Social sentiment (PRAW) | Yes | [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) |
| GDELT | Geopolitical news | Yes (public API) | Automatic |
| SEC EDGAR | 8-K filings | Yes (public RSS) | Automatic |

---

## Project Structure

```
stocksentinel/
├── main_scanner.py          # Tool A entry point
├── main_portfolio.py        # Tool B entry point
├── run_health_check.py      # Pre-flight connection test
├── config.py                # Centralised Config dataclass
│
├── core/
│   ├── event_bus.py         # Async pub/sub message bus
│   ├── db.py                # SQLite/SQLAlchemy models
│   └── alert_manager.py     # Twilio SMS dispatcher
│
├── data/
│   ├── market_stream.py     # Alpaca WebSocket feed
│   ├── historical_loader.py # Alpaca REST historical data
│   └── portfolio_feed.py    # Live position snapshot
│
├── signals/
│   ├── volume_breakout.py
│   ├── momentum_scorer.py
│   ├── anomaly_detector.py
│   ├── pairs_arbitrage.py
│   └── signal_aggregator.py
│
├── intelligence/
│   ├── news_fetcher.py      # NewsAPI + SEC EDGAR
│   ├── gdelt_monitor.py     # Geopolitical risk
│   ├── trump_tracker.py     # Political statement classifier
│   ├── finbert_analyzer.py  # FinBERT / keyword sentiment
│   ├── intel_aggregator.py  # Rolling per-ticker intel score
│   └── social_monitor.py   # Reddit + SentimentRadar
│
├── calibration/
│   ├── platt_calibrator.py  # CalibratedClassifierCV
│   ├── score_converter.py   # Probability → 1–10 score
│   ├── kelly_sizer.py       # Half-Kelly position sizing
│   └── training_pipeline.py # Outcome labelling + retraining
│
├── portfolio/
│   ├── position_tracker.py  # Trailing stops, ATR, persistence
│   ├── exit_strategy.py     # 7-rule exit engine
│   └── action_recommender.py
│
├── backtesting/
│   └── backtest_runner.py   # Backtrader signal replay
│
└── tests/                   # 291 tests (unit + integration)
```

---

## Running Tests

```bash
# All tests
python -m pytest tests/ -q

# Integration tests only
python -m pytest tests/test_integration.py -v

# With coverage report
pip install pytest-cov
python -m pytest tests/ --cov=. --cov-report=term-missing
```

---

## Safety Notes

- **Paper trading is always the default.** The `--live` flag and `ALPACA_PAPER_TRADING=false` must both be set explicitly to place real orders.
- **Half-Kelly sizing** (`KELLY_FRACTION_MULTIPLIER=0.5`) limits any single signal to a maximum of 25% of capital.
- **Stop-loss is hardcoded at −8%** (Rule 1 of the exit engine). It cannot be disabled and has no cooldown.
- Run `python run_health_check.py` before each session to verify all API connections are live.

---

## Contributing

Contributions are welcome. Please open an issue before submitting a pull request for significant changes. Run the full test suite (`pytest tests/ -q`) before submitting.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Disclaimer

This software is provided for **educational purposes only**. It is not financial advice. Past signal performance does not guarantee future results. Always paper-trade first. The authors accept no liability for trading losses.
