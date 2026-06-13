# Welcome to OmniTrade AI

> Multi-asset autonomous trading — crypto, stocks, sports betting.

## How We Use Claude

Vishal's usage, last 30 days:

Work Type Breakdown:
  Build Feature    ██████████░░░░░░░░░░░░  50%
  Debug & Fix      ███░░░░░░░░░░░░░░░░░░░  17%
  Analyze Data     ███░░░░░░░░░░░░░░░░░░░  17%
  Improve Quality  ███░░░░░░░░░░░░░░░░░░░  17%

Top Skills & Commands:
  /ruflo-autopilot:autopilot-loop  ████████████████████  20x/month
  /graphify                         ██░░░░░░░░░░░░░░░░░░  2x/month
  /ruflo-intelligence:intelligence  ██░░░░░░░░░░░░░░░░░░  2x/month
  /ruflo-loop-workers:loop-worker   ██░░░░░░░░░░░░░░░░░░  2x/month
  /ruflo-neural-trader:trader-train █░░░░░░░░░░░░░░░░░░░  1x/month

Top MCP Servers:
  claude-flow  ████████████████████  121 calls

## Your Setup Checklist

### Codebases
- [ ] [Crypto-AI](https://github.com/iamvishalsehgal/crypto-ai) — OmniTrade AI: multi-asset trading. Crypto (ccxt), stocks (yfinance/Alpaca), betting (ESPN/Odds API). RL agents, ensemble models, backtesting engine.
- [ ] [AI-Brain](https://github.com/iamvishalsehgal/ai-brain) — sibling repo in GIT/
- [ ] [Planty](https://github.com/iamvishalsehgal/planty) — sibling repo in GIT/ — smart plant care PWA
- [ ] [graphify-out](https://github.com/iamvishalsehgal/graphify-out) — sibling repo in GIT/ — knowledge graph output

### MCP Servers to Activate
- [ ] **claude-flow** — agent orchestration, neural memory (HNSW), embeddings, swarm coordination, autopilot loops. Install: `npx @claude-flow/cli@latest` → configure in Claude Code MCP settings. Backbone — 121 calls in 30 days.

### Skills to Know About
- **/ruflo-autopilot:autopilot-loop** — autonomous task loop. Goal-driven agent cycles persist across sessions. Most-used (20x/month). Use for long-running multi-session goals.
- **/graphify** — any input → knowledge graph. Maps domain concepts, code structure, research → linked nodes.
- **/ruflo-intelligence:intelligence** — neural pattern discovery + SONA learning. Queries trained intelligence layer for routing + pattern matching.
- **/ruflo-loop-workers:loop-worker** — background worker scheduling. Dispatches + monitors async workers for training, optimization, consolidation.
- **/ruflo-neural-trader:trader-train** — trains neural trading models (LSTM/Transformer). Feeds backtesting + live trading pipeline.
- **/ruflo-neural-trader:trader-signal** — generates trading signals from trained models. Used pre-execution.
- **/llm-council** — spawns 3-5 domain-expert agents from 207-agent library in parallel, chairman synthesizes verdict. Every substantive question → council automatically per CLAUDE.md.
- **/clear** — resets conversation context. Use between tasks → lean context window.

## Team Tips

### Read `docs/CONTEXT.md` first — not optional

Codebase uses controlled vocabulary: Raw Signal vs UnifiedSignal, Order vs Trade, SafetyGuard vs RiskManager, Halt vs CircuitBreaker. Distinctions load-bearing. Think Order = Trade → misread half execution layer. The 18-term glossary = API to understanding code. Read once, keep open.

### Three lanes, one engine

Crypto, stocks, betting share same pipeline: features → models → ensemble → risk → execution. Changes in `omnitrade/execution/` or `omnitrade/risk/` affect all three. Test cross-lane when touching shared code. Add to one lane → ask: generalize to other two?

### Zero-guard everything

Financial code breaks silently on div-by-zero + NaN. Guard denominators, close prices, exposures. Check recent commits for pattern. `a / b` → ensure `b` ≠ 0.

### Backtest before live, walk-forward gates every model change

Every model change → `omnitrade/backtesting/` before paper trading. Walk-forward backtester (`walk_forward.py`) + overfitting detector (`overfitting_detector.py`) = final arbiters. Degrade out-of-sample → doesn't land. No matter code elegance.

### Ensemble PnL is the only metric that ships

Individual model accuracy gains meaningless if blended PnL drops. `janus_blender.py` allocates capital across models by cumulative PnL. Optimize output, not component.

### The AutoRetrainer runs every 24 hours

Retrains all lane models on fresh data, adapts ensemble weights via softmax over cumulative per-model PnL. State persists to `models/saved/retrain_state.json`. Don't manually edit saved model weights — retrainer overwrites. Weights change overnight → retrainer, not ghost.

### Claude is your first reviewer

Before PR, paste: "Review my diff against main for correctness bugs, financial edge cases, and whether I missed anything in the shared layers." Council-first → Claude spawns agents, debates, synthesizes. Let it.

### API keys are fragile — check env vars early

System needs real data: Alpaca (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`), ccxt exchange keys, The Odds API (`ODDS_API_KEY` — free tier, 500 req/month), ESPN (free, no key). Missing env vars → cryptic failures deep in stack, not clean startup errors. Run unit tests first (`test_paper_wallet.py`, `test_asset_router.py`, `test_config_validation.py`) → verify env before chasing model-level bugs.

### Terminology landmines

- `execute_trade()` in TradeExecutor places **Order**, not Trade. Known misnomer.
- `_trade_history` in executors stores **Orders**, not Trades.
- "Indicator" = "feature" in this codebase — no distinction.
- BACK/LAY/PASS in betting ↔ BUY/SELL/HOLD in trading. Same semantics, diff domain language.

## Get Started

Paste into Claude Code for guided orientation:

> I'm new to OmniTrade AI. Read `docs/CONTEXT.md`, `docs/adr/0002-ensemble-voter-delegation.md`, and `docs/adr/0003-unified-halt-delegation.md`. Then read `omnitrade/config/asset_types.py` and `omnitrade/ensemble/voting_system.py`. Explain to me, with concrete code paths, how a BUY signal flows from a model's `predict()` call through the EnsembleVoter, through the AssetRouter, through SafetyGuard's pre-flight checks, and finally into a PaperWallet order — and what stops it along the way. Use the exact terminology from CONTEXT.md (Raw Signal, UnifiedSignal, Order, Trade, SafetyVerdict, Halt). Draw the flow as a text diagram I can keep.

Works with zero API keys, teaches council pattern (CLAUDE.md's default), produces reference diagram you'll use daily.