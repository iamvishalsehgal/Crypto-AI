# council-first (DEFAULT — always active)

Every substantive question/task → LLM Council pattern with intelligence routing. Never answer direct without deliberation.

1. Pre-task: `npx @claude-flow/cli@latest hooks route --task "<description>"` — get optimal agent types + model tier
2. Match ~207 agents in `~/.claude/agents/` + project agents in `./agents/`
3. Spawn 3-5 agents PARALLEL via Agent tool with personas + task
4. Chairman (session model) synthesizes: consensus, disagreements, verdict, trade-offs
5. Present chairman output + collapsible `<details>` with raw per-agent responses
6. Post-task: `npx @claude-flow/cli@latest hooks model-outcome --task "<desc>" --outcome <success|failure> --model <model>`

Intelligence-pretrained: `.claude-flow/neural/` (HNSW 150x, MoE 82%, 150 patterns). `./agents/` → 5 optimized configs.

## Agent skills

### Issue tracker

GH Issues on `iamvishalsehgal/Crypto-AI`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `docs/CONTEXT.md` + `docs/adr/` at repo root. See `docs/agents/domain.md`.

### Auto-learning pipeline

`AutoRetrainer` (`omnitrade/learning/`) retrains all lane models every 24h on fresh data. Records trade outcomes → adapts ensemble weights via softmax over cumulative PnL. State in `models/saved/retrain_state.json` across restarts.

### Data sources (no mock/synthetic data)

All training data real. Crypto: `ccxt` OHLCV. Stocks: `yfinance` + Alpaca. Betting: ESPN public API (free, real scores — no API key) for historical; The Odds API (free tier, 500 req/month) for live odds. No synthetic/mock generators in codebase.