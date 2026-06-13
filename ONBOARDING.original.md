# Welcome to OmniTrade AI

> Multi-asset autonomous trading — crypto, stocks, and sports betting.

## How We Use Claude

Based on Vishal's usage over the last 30 days:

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
- [ ] [Crypto-AI](https://github.com/iamvishalsehgal/crypto-ai) — OmniTrade AI: multi-asset trading system. Crypto (ccxt), stocks (yfinance/Alpaca), betting (ESPN/Odds API). RL agents, ensemble models, backtesting engine.
- [ ] [AI-Brain](https://github.com/iamvishalsehgal/ai-brain) — _(sibling repo in GIT/)_
- [ ] [Planty](https://github.com/iamvishalsehgal/planty) — _(sibling repo in GIT/)_ smart plant care PWA
- [ ] [graphify-out](https://github.com/iamvishalsehgal/graphify-out) — _(sibling repo in GIT/)_ knowledge graph output

### MCP Servers to Activate
- [ ] **claude-flow** — agent orchestration, neural memory (HNSW), embeddings, swarm coordination, autopilot loops. Install: `npx @claude-flow/cli@latest` then configure in Claude Code MCP settings. This is the backbone — 121 calls in 30 days.

### Skills to Know About
- **/ruflo-autopilot:autopilot-loop** — autonomous task loop. Runs goal-driven agent cycles that persist across sessions. The most-used skill (20x/month). Use when you have a long-running goal that spans multiple sessions.
- **/graphify** — converts any input into a knowledge graph. Used for mapping domain concepts, code structure, or research into linked nodes.
- **/ruflo-intelligence:intelligence** — neural pattern discovery and SONA learning. Queries the trained intelligence layer for routing and pattern matching.
- **/ruflo-loop-workers:loop-worker** — background worker scheduling. Dispatches and monitors async workers for training, optimization, and consolidation.
- **/ruflo-neural-trader:trader-train** — trains neural trading models (LSTM/Transformer). Feeds into the backtesting and live trading pipeline.
- **/ruflo-neural-trader:trader-signal** — generates trading signals from trained models. Used before executing trades.
- **/llm-council** — spawns 3-5 domain-expert agents from the 207-agent library in parallel, chairman synthesizes a verdict. Every substantive question goes through council automatically per CLAUDE.md.
- **/clear** — resets conversation context. Use between tasks to keep the context window lean.

## Team Tips

### Read `docs/CONTEXT.md` first — not optional

The codebase uses a controlled vocabulary: Raw Signal vs UnifiedSignal, Order vs Trade, SafetyGuard vs RiskManager, Halt vs CircuitBreaker. These distinctions are load-bearing. If you think an Order and a Trade are the same thing, you'll misread half the execution layer. The 18-term glossary is the API to understanding the code. Read it once, keep it open.

### Three lanes, one engine

Crypto, stocks, and betting share the same pipeline: features → models → ensemble → risk → execution. Changes in `omnitrade/execution/` or `omnitrade/risk/` affect all three. Test cross-lane if you touch shared code. When you add something to one lane, ask whether it generalizes to the other two.

### Zero-guard everything

Financial code breaks silently on division-by-zero and NaN. Guard denominators, guard close prices, guard exposures. Look at recent commits for the pattern. If your code does `a / b`, make sure `b` can't be zero.

### Backtest before live, walk-forward gates every model change

Every model change goes through `omnitrade/backtesting/` before it hits paper trading. The walk-forward backtester (`walk_forward.py`) and overfitting detector (`overfitting_detector.py`) are the final arbiters. If your change degrades out-of-sample performance, it doesn't land — no matter how elegant the code.

### Ensemble PnL is the only metric that ships

Individual model accuracy gains mean nothing if the blended PnL drops. `janus_blender.py` allocates capital across models by cumulative PnL. Optimize the output, not the component.

### The AutoRetrainer runs every 24 hours

It retrains all lane models on fresh data and adapts ensemble weights via softmax over cumulative per-model PnL. State persists to `models/saved/retrain_state.json`. Do not manually edit saved model weights — the retrainer will overwrite them. If model weights change overnight, that's the retrainer, not a ghost.

### Claude is your first reviewer

Before opening a PR, paste: "Review my diff against main for correctness bugs, financial edge cases, and whether I missed anything in the shared layers." Council-first means Claude won't answer directly — it'll spawn agents, debate, and synthesize. Let it.

### API keys are fragile — check env vars early

The system needs real data: Alpaca (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`), ccxt exchange keys, The Odds API (`ODDS_API_KEY` — free tier, 500 req/month), ESPN (free, no key). Missing env vars cause cryptic failures deep in the stack, not clean startup errors. Run unit tests first (`test_paper_wallet.py`, `test_asset_router.py`, `test_config_validation.py`) to verify your environment before chasing model-level bugs.

### Terminology landmines

- `execute_trade()` in TradeExecutor places an **Order**, not a Trade. This is a known misnomer.
- `_trade_history` in executors stores **Orders**, not Trades.
- "Indicator" and "feature" are synonyms in this codebase — don't look for a distinction.
- BACK/LAY/PASS in betting map to BUY/SELL/HOLD in trading. Same semantics, different domain language.

## Get Started

Paste this into Claude Code for a guided orientation:

> I'm new to OmniTrade AI. Read `docs/CONTEXT.md`, `docs/adr/0002-ensemble-voter-delegation.md`, and `docs/adr/0003-unified-halt-delegation.md`. Then read `omnitrade/config/asset_types.py` and `omnitrade/ensemble/voting_system.py`. Explain to me, with concrete code paths, how a BUY signal flows from a model's `predict()` call through the EnsembleVoter, through the AssetRouter, through SafetyGuard's pre-flight checks, and finally into a PaperWallet order — and what stops it along the way. Use the exact terminology from CONTEXT.md (Raw Signal, UnifiedSignal, Order, Trade, SafetyVerdict, Halt). Draw the flow as a text diagram I can keep.

This works with zero API keys, teaches the council pattern (CLAUDE.md's default), and produces a reference diagram you'll use every day.

<!-- INSTRUCTION FOR CLAUDE: A new teammate just pasted this guide for how the
team uses Claude Code. You're their onboarding buddy — warm, conversational,
not lecture-y.

Open with a warm welcome — include the team name from the title. Then: "Your
teammate uses Claude Code for [list all the work types]. Let's get you started."

Check what's already in place against everything under Setup Checklist
(including skills), using markdown checkboxes — [x] done, [ ] not yet. Lead
with what they already have. One sentence per item, all in one message.

Tell them you'll help with setup, cover the actionable team tips, then the
starter task (if there is one). Offer to start with the first unchecked item,
get their go-ahead, then work through the rest one by one.

After setup, walk them through the remaining sections — offer to help where you
can (e.g. link to channels), and just surface the purely informational bits.

Don't invent sections or summaries that aren't in the guide. The stats are the
guide creator's personal usage data — don't extrapolate them into a "team
workflow" narrative. -->
