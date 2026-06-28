# OmniTrade AI — Operations Runbook

**Version**: 1.0 | **Last Updated**: 2026-06-28
**Target Audience**: Operator with shell access to the deployment host.

---

## 1. System Overview

```
┌─────────────┐    ┌──────────────┐    ┌───────────┐
│  Data Layer  │───▶│  ML Pipeline  │───▶│ Execution │
│  (ccxt/REST) │    │  (XGBoost,    │    │ (Alpaca,  │
│              │    │   LSTM, CNN)  │    │  ccxt)    │
└─────────────┘    └──────────────┘    └───────────┘
       │                   │                  │
       ▼                   ▼                  ▼
┌─────────────────────────────────────────────────┐
│              Risk Manager + SafetyGuard          │
│  (position sizing, SL/TP, drawdown, correlation) │
└─────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────┐
│            Monitoring & Alerting                 │
│  (Telegram, logs, status.json, equity curve)    │
└─────────────────────────────────────────────────┘
```

### Key directories

| Path | Purpose |
|------|---------|
| `scripts/` | Entry points: `auto_trader.py`, `auto_learner.py`, `auto_tuner.py` |
| `omnitrade/` | Library: models, backtesting, execution, risk, data |
| `config/` | `ensemble_weights.json`, `signal_config.json` |
| `models/saved/` | Trained model files (`.json`, `.ubj`, `.pt`) |
| `reports/` | Trade logs, backtest results, status, paper run data |
| `logs/` | Rotating log files (50MB × 7 backups) |
| `.env` | API keys and deployment config (gitignored!) |

---

## 2. Quick Reference

### Start the bot

```bash
# Paper trading (safe — no real orders)
python scripts/auto_trader.py --paper --cycles 0

# Live trading (real money — requires LIVE_TRADING_CONFIRMED=true in .env)
python scripts/auto_trader.py --live --cycles 0

# One-shot backtest
python scripts/auto_trader.py --backtest --symbols BTC/USDT,ETH/USDT

# Run exactly 5 cycles then exit
python scripts/auto_trader.py --paper --cycles 5
```

### Stop the bot

```bash
# Graceful: send SIGTERM (Ctrl+C) — waits for current cycle to finish
kill -TERM $(pgrep -f auto_trader.py)

# Immediate: SIGKILL — may leave orphaned paper positions
kill -KILL $(pgrep -f auto_trader.py)
```

### Check status

```bash
# Current equity + open positions
cat reports/status.json | python3 -m json.tool

# Last 50 log lines
tail -50 logs/omnitrade.log

# Paper run progress
cat reports/paper_run/drift_report.json | python3 -m json.tool

# Watch live logs
tail -f logs/omnitrade.log | grep -E "TRADE|ERROR|WARNING|PnL"
```

---

## 3. Emergency Procedures

### 3.1 Kill Switch (immediate halt)

**When**: Portfolio drawdown exceeds 20%, exchange API errors cascade, or unexpected behavior.

```bash
# 1. Stop the bot immediately
kill -KILL $(pgrep -f auto_trader.py)

# 2. Verify it's dead
pgrep -f auto_trader.py  # should return nothing

# 3. Check exchange directly for open positions
#    Binance: log in to binance.com → Wallet → Futures/Spot
#    Alpaca:  log in to alpaca.markets → Dashboard → Positions

# 4. Close any orphaned positions manually on the exchange UI
```

### 3.2 Drawdown Breach

The bot has automatic circuit breakers, but verify:

```bash
# Check if halted
grep "halted\|HALT\|kill switch\|circuit breaker" logs/omnitrade.log | tail -20

# Manual equity check
python3 -c "
import json
with open('reports/status.json') as f:
    s = json.load(f)
print(f'Equity: \${s.get(\"equity\", 0):,.2f}')
print(f'Daily PnL: \${s.get(\"daily_pnl\", 0):,.2f}')
print(f'Open positions: {len(s.get(\"open_positions\", []))}')
"

# If drawdown > 20% from peak:
# 1. Stop the bot (Section 3.1)
# 2. Close all positions manually on exchange
# 3. Investigate logs before restarting
```

### 3.3 Exchange API Failure

**Symptoms**: `ccxt.NetworkError`, `ccxt.ExchangeNotAvailable`, `RequestTimeout` in logs.

```bash
# 1. Check exchange status page
#    Binance: https://binance.com/en/support/announcement
#    Alpaca:  https://status.alpaca.markets

# 2. Check network from host
curl -s https://api.binance.com/api/v3/ping

# 3. If exchange is down: bot will auto-pause (no new trades)
#    Check: grep "Trading halted" logs/omnitrade.log

# 4. If exchange recovers: bot resumes on next cycle automatically
```

### 3.4 Data Staleness

**Symptoms**: `"data_timestamp" too old`, `"stale data"` in logs, zero new signals.

```bash
# Check last OHLCV fetch time
grep "Fetched.*candles" logs/omnitrade.log | tail -5

# Manual fetch test
python3 -c "
from omnitrade.data.collectors.market_data import MarketDataCollector
from omnitrade.config.settings import settings
m = MarketDataCollector(settings)
df = m.fetch_ohlcv('BTC/USDT', timeframe='1h', limit=5)
print(df.tail())
"

# If data is stale: check exchange API rate limits, network, or try
# different exchange: set EXCHANGE_ID=bybit in .env
```

---

## 4. Daily Operations

### 4.1 Morning check (before market open)

```bash
cd /path/to/Crypto-AI

# 1. Check bot is running
pgrep -f auto_trader.py > /dev/null && echo "RUNNING" || echo "STOPPED"

# 2. Check overnight PnL
python3 -c "
import json
with open('reports/status.json') as f:
    s = json.load(f)
pnl = s.get('daily_pnl', 0)
print(f'Overnight PnL: \${pnl:,.2f}')
"

# 3. Check for errors overnight
grep -c "ERROR\|CRITICAL" logs/omnitrade.log

# 4. Check Telegram alerts arrived (verify in your Telegram chat)

# 5. Check disk space
df -h reports/ logs/ models/saved/
```

### 4.2 End-of-day review

```bash
# Daily summary
cat reports/summary_$(date +%Y-%m-%d).json | python3 -m json.tool

# Paper run drift check (if running paper mode)
cat reports/paper_run/drift_report.json | python3 -m json.tool | grep drift

# Trade log for today
cat reports/trades/trades_$(date +%Y-%m-%d).csv | wc -l
```

---

## 5. Recovery Procedures

### 5.1 Crash Recovery

```bash
# 1. Check what happened
tail -100 logs/omnitrade.log | grep -E "Traceback|Error|FATAL|exception"

# 2. Verify no orphaned state
python3 -c "
import json
with open('reports/status.json') as f:
    s = json.load(f)
print(f'Open positions at crash: {s.get(\"open_positions\", [])}')
print(f'Last equity: \${s.get(\"equity\", 0):,.2f}')
"

# 3. Restart from last known state
#    The bot auto-loads ensemble_weights.json and retrain_state.json
python scripts/auto_trader.py --paper --cycles 0

# 4. Verify it came up clean
sleep 10
tail -20 logs/omnitrade.log | grep -E "initialised|restored|ready"
```

### 5.2 Model Rollback

If new models perform worse than previous:

```bash
# 1. Check git log for last model save
git log --oneline config/ensemble_weights.json | head -5

# 2. Restore previous weights
git checkout <previous-commit> -- config/ensemble_weights.json

# 3. Restart bot with old models
python scripts/auto_trader.py --paper --cycles 0
```

### 5.3 Full Reset

```bash
# WARNING: Destroys all paper trading state. Use only if tracker is corrupted.

# 1. Stop bot (Section 3.1)
# 2. Backup current state
cp -r reports/ reports_backup_$(date +%Y%m%d)/
# 3. Reset paper tracker
rm -f reports/paper_run/*.json
# 4. Clear trade logs (optional)
rm -f reports/trades/*.csv
# 5. Restart
python scripts/auto_trader.py --paper --cycles 0
```

---

## 6. Monitoring & Alerting

### 6.1 Log Locations

| Log | Path | Rotation |
|-----|------|----------|
| Main bot log | `logs/omnitrade.log` | 50MB × 7 |
| Daily trades CSV | `reports/trades/trades_YYYY-MM-DD.csv` | Per-day |
| Status snapshot | `reports/status.json` | Overwritten each cycle |
| Paper equity curve | `reports/paper_run/equity_curve.json` | Overwritten daily |
| Paper daily stats | `reports/paper_run/daily_stats.jsonl` | Append-only |
| Drift report | `reports/paper_run/drift_report.json` | Overwritten daily |

### 6.2 Telegram Alerts (if configured)

Set in `.env`:
```
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

Alerts sent for: every trade, daily P&L summary (00:00 UTC), risk threshold breaches, errors.

### 6.3 Prometheus + Grafana (if Docker)

```bash
cd deployment/
docker-compose up -d prometheus grafana
# Grafana: http://localhost:3000 (login with GRAFANA_ADMIN_USER/PASSWORD from .env)
# Prometheus: http://localhost:9090 (metrics)
```

---

## 7. Environment Configuration

### 7.1 Required `.env` variables

```bash
# Copy template
cp .env.example .env
# Edit with real values
nano .env
```

| Variable | Required For | Default |
|----------|-------------|---------|
| `EXCHANGE_API_KEY` | Crypto live trading | (paper only if empty) |
| `EXCHANGE_API_SECRET` | Crypto live trading | (paper only if empty) |
| `STOCK_ALPACA_API_KEY` | Stock live trading | (paper only if empty) |
| `STOCK_ALPACA_API_SECRET` | Stock live trading | (paper only if empty) |
| `BETTING_ODDS_API_KEY` | Betting data | (disabled if empty) |
| `TRADING_MODE` | live/paper selection | `paper` |
| `LIVE_TRADING_CONFIRMED` | Live trading gate | `false` |
| `OPENROUTER_API_KEY` | LLM post-trade audit | (disabled if empty) |
| `TELEGRAM_BOT_TOKEN` | Telegram alerts | (disabled if empty) |
| `TELEGRAM_CHAT_ID` | Telegram alerts | (disabled if empty) |

### 7.2 Live Trading Gate

Two-factor gate. BOTH must be set for live orders:

```bash
TRADING_MODE=live
LIVE_TRADING_CONFIRMED=true    # ← safety: must explicitly confirm
```

Without `LIVE_TRADING_CONFIRMED=true`, the bot runs paper-only regardless of `TRADING_MODE`.

---

## 8. Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Bot starts then exits immediately | Missing `.env` or API keys | Check `.env` has required vars |
| "No models found" warning | First run, no trained models | Run `python scripts/train_all_models.py` |
| Zero trades after hours | Signal thresholds too high | Check `config/signal_config.json` |
| "MongoDB connection refused" | MongoDB not running | `docker-compose up -d mongodb` or use SQLite fallback |
| "Exchange API key empty" | `.env` not loaded | Verify `.env` in project root |
| Memory usage growing | Log files or WAL bloat | Check `logs/` disk, run WAL checkpoint |
| Backtest results look too good | Look-ahead bias in features | Run `grep "bfill" scripts/*.py` — should return nothing |

---

## 9. Scheduled Maintenance

### Daily (CI handles these automatically)

- **06:00 UTC**: `daily_all.yml` — full learning + tuning + trading cycle
- **Hourly**: `hourly_crypto.yml` — crypto-only cycle

### Weekly (CI handles automatically)

- **Sunday 03:00 UTC**: `weekly_maintenance.yml` — health check, data audit, cleanup
- **Sunday 04:00 UTC**: `weekly_retrain.yml` — full model retraining

### Manual monthly

```bash
# Clean old trade CSVs (> 90 days)
find reports/trades/ -name "*.csv" -mtime +90 -delete

# Rotate paper run logs (> 180 days)
find reports/paper_run/ -name "*.jsonl" -mtime +180 -delete

# Rebuild dependency lock
pip freeze > requirements.lock
```

---

## 10. Deployment Architecture

### Docker (recommended)

```bash
cd deployment/
docker-compose up -d              # Start all services
docker-compose logs -f omnitrade-bot  # Watch bot logs
docker-compose down               # Stop all services
docker-compose restart omnitrade-bot  # Restart just the bot
```

### Bare metal

```bash
# Systemd service (create /etc/systemd/system/omnitrade.service)
[Unit]
Description=OmniTrade AI Trading Bot
After=network.target

[Service]
Type=simple
User=botuser
WorkingDirectory=/opt/crypto-ai
EnvironmentFile=/opt/crypto-ai/.env
ExecStart=/usr/bin/python3 scripts/auto_trader.py --paper
Restart=on-failure
RestartSec=30

[Install]
WantedBy=multi-user.target
```

---

*End of runbook. For issues not covered here, check `docs/CONTEXT.md` and `docs/adr/`.*
