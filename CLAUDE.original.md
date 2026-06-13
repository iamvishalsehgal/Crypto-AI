# council-first (DEFAULT — always active)

For EVERY substantive question or task, use the LLM Council pattern with intelligence routing. Never answer directly without deliberation.

1. Pre-task: `npx @claude-flow/cli@latest hooks route --task "<description>"` — get optimal agent types + model tier
2. Match against ~207 agents in `~/.claude/agents/` + project agents in `./agents/`
3. Spawn 3-5 agents in PARALLEL via Agent tool with their personas + task
4. Chairman (session model) synthesizes: consensus, disagreements, verdict, trade-offs
5. Present chairman output + collapsible `<details>` with raw per-agent responses
6. Post-task: `npx @claude-flow/cli@latest hooks model-outcome --task "<desc>" --outcome <success|failure> --model <model>`

This project is intelligence-pretrained: `.claude-flow/neural/` (HNSW 150x, MoE 82%, 150 patterns). `./agents/` has 5 optimized configs.

## Agent skills

### Issue tracker

GitHub Issues on `iamvishalsehgal/Crypto-AI`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical names: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `docs/CONTEXT.md` + `docs/adr/` at repo root. See `docs/agents/domain.md`.

### Auto-learning pipeline

`AutoRetrainer` (omnitrade/learning/) retrains all lane models every 24h on fresh data. Records every trade outcome → adapts ensemble weights via softmax over cumulative PnL. State persisted to `models/saved/retrain_state.json` across restarts.

### Data sources (no mock/synthetic data)

All training data must be real. Crypto: ccxt OHLCV. Stocks: yfinance + Alpaca. Betting: ESPN public API (free, real scores — no API key) for historical results; The Odds API (free tier, 500 req/month) for live odds. No synthetic/mock data generators remain in the codebase.
