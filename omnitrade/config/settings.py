"""
Central configuration for OmniTrade AI.

Uses pydantic BaseSettings for validation and automatic environment variable loading.
All settings can be overridden via environment variables or a .env file.
"""

import warnings
from pathlib import Path
from typing import List, Optional, Tuple

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ExchangeSettings(BaseSettings):
    """Configuration for the cryptocurrency exchange connection."""

    model_config = SettingsConfigDict(env_prefix="EXCHANGE_")

    name: str = Field(default="bybit", description="Exchange identifier (ccxt-compatible)")
    api_key: str = Field(default="", description="Exchange API key")
    api_secret: str = Field(default="", description="Exchange API secret")
    sandbox_mode: bool = Field(default=True, description="Use exchange sandbox/testnet")
    supported_symbols: List[str] = Field(
        default=["BTC/USDT", "ETH/USDT"],
        description="Trading pairs the bot is allowed to operate on",
    )
    rate_limit: int = Field(default=1200, description="API rate limit in ms between requests")


class DatabaseSettings(BaseSettings):
    """Configuration for MongoDB storage."""

    model_config = SettingsConfigDict(env_prefix="DB_")

    uri: str = Field(
        default="mongodb://localhost:27017",
        description="MongoDB connection URI",
    )
    name: str = Field(default="omnitrade", description="Database name")
    connection_timeout_ms: int = Field(
        default=5000, description="Connection timeout in milliseconds"
    )
    server_selection_timeout_ms: int = Field(
        default=5000, description="Server selection timeout in milliseconds"
    )

    def model_post_init(self, __context):
        """Warn when using default MongoDB URI without authentication."""
        if self.uri == "mongodb://localhost:27017":
            import logging
            logging.getLogger(__name__).warning(
                "MongoDB URI is the default (mongodb://localhost:27017) — "
                "no authentication configured. Set DB_URI to a secured "
                "MongoDB Atlas or authenticated replica set for production use."
            )


class TradingSettings(BaseSettings):
    """Risk and position management parameters."""

    model_config = SettingsConfigDict(env_prefix="TRADING_")

    max_position_size: float = Field(
        default=0.10, description="Maximum fraction of portfolio per position"
    )
    stop_loss: float = Field(default=0.02, description="Stop-loss as fraction of position value")
    take_profit: float = Field(default=0.04, description="Take-profit as fraction of position value")
    max_daily_drawdown: float = Field(
        default=0.05, description="Maximum allowed daily drawdown fraction"
    )
    max_open_trades: int = Field(default=3, description="Maximum concurrent open trades")
    label_threshold: float = Field(
        default=0.02,
        description="Minimum forward return (absolute) to label BUY/SELL. "
                    "Must exceed round-trip costs (fees+slippage ~0.3%). "
                    "Aligns with take_profit target — set to 0.5× take_profit minimum.",
    )
    initial_paper_balance: float = Field(
        default=10_000,
        description="Starting paper-trading balance. Overridden by status.json on restart.",
    )
    min_confidence: float = Field(
        default=0.65,
        description="Minimum confidence threshold to execute a trade signal "
                    "(0.0 = always execute, 1.0 = only near-certain signals).",
    )


class SafetySettings(BaseSettings):
    """Safety guardrails — fees, reserves, cooldowns, kill switches."""

    model_config = SettingsConfigDict(env_prefix="SAFETY_")

    # Fee protection
    max_fee_per_trade_pct: float = Field(
        default=0.002, description="Max acceptable fee as fraction of trade size"
    )
    max_daily_fees: float = Field(
        default=50.0, description="Hard cap on total fees paid per day (USD)"
    )
    min_profit_after_fees: float = Field(
        default=0.005, description="Minimum expected profit after fees to justify trade"
    )

    # Balance reserves
    reserve_balance_pct: float = Field(
        default=0.20, description="Fraction of balance that must NEVER be traded (emergency fund)"
    )
    min_trade_size_usd: float = Field(
        default=10.0, description="Minimum trade size in USD"
    )
    min_balance_to_trade: float = Field(
        default=100.0, description="Stop trading entirely if balance drops below this"
    )

    # Cooldowns
    cooldown_after_trade_sec: int = Field(
        default=30, description="Minimum seconds between trades on the same symbol"
    )
    cooldown_after_loss_sec: int = Field(
        default=120, description="Extra cooldown after a losing trade"
    )
    max_trades_per_hour: int = Field(
        default=10, description="Maximum trades allowed per rolling hour"
    )
    max_trades_per_day: int = Field(
        default=50, description="Maximum trades allowed per day"
    )

    # Data freshness
    max_data_age_sec: int = Field(
        default=300, description="Reject data older than this many seconds"
    )

    # Volatility
    max_atr_multiplier: float = Field(
        default=3.0, description="Skip trading if ATR > this * 20-period average ATR"
    )

    # Kill switches
    kill_on_consecutive_losses: int = Field(
        default=5, description="Halt all trading after N consecutive losses"
    )
    kill_on_equity_drop_pct: float = Field(
        default=0.15, description="Halt all trading if equity drops this much from peak"
    )


class DataSettings(BaseSettings):
    """Data collection and storage parameters."""

    model_config = SettingsConfigDict(env_prefix="DATA_")

    ohlcv_timeframes: List[str] = Field(
        default=["1m", "5m", "15m", "1h", "4h", "1d"],
        description="Candlestick timeframes to collect",
    )
    lookback_days: int = Field(
        default=730, description="Number of historical days to fetch"
    )
    fred_api_key: str = Field(default="", description="FRED API key for macro data")


class ModelSettings(BaseSettings):
    """Hyperparameters for ML/RL models."""

    model_config = SettingsConfigDict(env_prefix="MODEL_")

    # LSTM
    lstm_units: int = Field(default=128, description="Hidden units per LSTM layer")
    lstm_layers: int = Field(default=2, description="Number of stacked LSTM layers")
    lstm_learning_rate: float = Field(default=1e-3, description="LSTM optimiser learning rate")

    # Double DQN
    ddqn_learning_rate: float = Field(default=0.001, description="DDQN optimiser learning rate")
    ddqn_gamma: float = Field(default=0.99, description="Discount factor")
    ddqn_epsilon: float = Field(default=1.0, description="Initial exploration rate")
    ddqn_epsilon_min: float = Field(default=0.01, description="Minimum exploration rate")
    batch_size: int = Field(default=64, description="Training mini-batch size")

    # PPO (stable-baselines3)
    ppo_learning_rate: float = Field(default=3e-4, description="PPO learning rate")
    ppo_n_steps: int = Field(default=2048, description="Steps per PPO rollout")
    ppo_batch_size: int = Field(default=64, description="PPO mini-batch size")
    ppo_n_epochs: int = Field(default=10, description="PPO optimisation epochs per rollout")
    ppo_gamma: float = Field(default=0.99, description="PPO discount factor")
    ppo_gae_lambda: float = Field(default=0.95, description="PPO GAE lambda")
    ppo_ent_coef: float = Field(default=0.01, description="PPO entropy coefficient for exploration")
    ppo_clip_range: float = Field(default=0.2, description="PPO clipping range")
    ppo_lstm_hidden_size: int = Field(default=128, description="RecurrentPPO LSTM hidden size")
    ppo_n_lstm_layers: int = Field(default=2, description="RecurrentPPO LSTM layers")

    # LightGBM
    lightgbm_n_estimators: int = Field(default=500, description="LightGBM boosting rounds")
    lightgbm_max_depth: int = Field(default=6, description="LightGBM max tree depth")
    lightgbm_learning_rate: float = Field(default=0.1, description="LightGBM learning rate")

    # XGBoost
    xgboost_n_estimators: int = Field(default=500, description="Number of boosting rounds")


class SentimentSettings(BaseSettings):
    """NLP sentiment analysis parameters."""

    model_config = SettingsConfigDict(env_prefix="SENTIMENT_")

    finbert_model: str = Field(
        default="ProsusAI/finbert", description="HuggingFace model ID for FinBERT"
    )
    use_vader: bool = Field(
        default=True,
        description="Use VADER sentiment (lightweight, no GPU). False = FinBERT if available.",
    )
    reddit_subreddits: List[str] = Field(
        default=["cryptocurrency", "bitcoin", "ethereum"],
        description="Subreddits to scrape for sentiment",
    )
    reddit_client_id: str = Field(default="", description="Reddit API client ID")
    reddit_client_secret: str = Field(default="", description="Reddit API client secret")
    twitter_bearer_token: str = Field(default="", description="Twitter/X API bearer token")
    news_api_key: str = Field(default="", description="NewsAPI key")


class MonitoringSettings(BaseSettings):
    """Alerting and observability settings."""

    model_config = SettingsConfigDict(env_prefix="MONITORING_")

    telegram_bot_token: str = Field(default="", description="Telegram bot token for alerts")
    telegram_chat_id: str = Field(default="", description="Telegram chat/channel ID")
    grafana_url: str = Field(default="http://localhost:3000", description="Grafana dashboard URL")
    health_check_interval: int = Field(
        default=60, description="Seconds between health-check pings"
    )


class FeatureSettings(BaseSettings):
    """Feature engineering parameters."""

    model_config = SettingsConfigDict(env_prefix="FEATURE_")

    top_k_features: int = Field(
        default=20, description="Number of top features to retain after selection"
    )
    feature_importance_threshold: float = Field(
        default=0.01, description="Minimum importance score to keep a feature"
    )


class BacktestingSettings(BaseSettings):
    """Backtesting and walk-forward validation parameters."""

    model_config = SettingsConfigDict(env_prefix="BACKTEST_")

    walk_forward_windows: int = Field(
        default=5, description="Number of walk-forward splits"
    )
    overfitting_threshold: float = Field(
        default=0.30,
        description="Max allowed gap between in-sample and out-of-sample performance",
    )
    min_trades_per_window: int = Field(
        default=30, description="Minimum trades required per validation window"
    )
    transaction_fee: float = Field(
        default=0.001, description="Simulated transaction fee (fraction)"
    )
    slippage: float = Field(
        default=0.0005, description="Simulated slippage (fraction)"
    )


class StockSettings(BaseSettings):
    """Stock trading configuration (Alpaca Markets + yfinance)."""

    model_config = SettingsConfigDict(env_prefix="STOCK_")

    alpaca_api_key: str = Field(default="", description="Alpaca API key ID")
    alpaca_api_secret: str = Field(default="", description="Alpaca API secret key")
    alpaca_paper: bool = Field(default=True, description="Use Alpaca paper trading endpoint")
    supported_tickers: List[str] = Field(
        default=["AAPL", "TSLA", "SPY"],
        description="Stock tickers the bot is allowed to trade",
    )
    data_lookback_years: int = Field(
        default=2, description="Years of historical data to fetch per ticker"
    )
    min_market_cap: float = Field(
        default=1e9, description="Minimum market cap filter (USD)"
    )
    max_position_pct: float = Field(
        default=0.15, description="Max portfolio fraction per stock position"
    )


class OnChainSettings(BaseSettings):
    """On-chain / blockchain data configuration."""

    model_config = SettingsConfigDict(env_prefix="ONCHAIN_")

    alchemy_api_key: str = Field(default="", description="Alchemy API key")
    glassnode_api_key: str = Field(default="", description="Glassnode API key")
    etherscan_api_key: str = Field(default="", description="Etherscan API key")
    eth_price_estimate: float = Field(
        default=3000.0, description="Current ETH/USD price for whale transfer filtering"
    )
    rate_limit_calls_per_sec: float = Field(
        default=5.0, description="Max API calls per second"
    )
    http_timeout_sec: int = Field(default=30, description="HTTP request timeout seconds")
    whale_min_value_usd: float = Field(
        default=100_000.0, description="Minimum USD value for whale transfer detection"
    )


class BettingSettings(BaseSettings):
    """Sports betting configuration."""

    model_config = SettingsConfigDict(env_prefix="BETTING_")

    odds_api_key: str = Field(default="", description="The Odds API key")
    sportsbooks: List[str] = Field(
        default=["pinnacle", "betfair"],
        description="Sportsbooks to fetch odds from",
    )
    supported_sports: List[str] = Field(
        default=["soccer_epl", "basketball_nba", "americanfootball_nfl"],
        description="Sport keys to trade (The Odds API format)",
    )
    max_stake_pct: float = Field(
        default=0.02, description="Maximum bankroll fraction per bet (Kelly safety cap)"
    )
    kelly_fraction: float = Field(
        default=0.25,
        description="Fraction of full Kelly to apply (0.25 = quarter Kelly)",
    )
    min_edge_pct: float = Field(
        default=0.05,
        description="Minimum edge over implied probability to place a bet",
    )
    max_daily_stakes: int = Field(
        default=20, description="Maximum number of bets per day"
    )
    max_consecutive_losses: int = Field(
        default=8, description="Halt betting after N consecutive losses"
    )
    bankroll: float = Field(
        default=1000.0, description="Initial bankroll for paper betting"
    )


class WebScraperSettings(BaseSettings):
    """Rate-limiting and HTTP configuration for the web scraper."""

    model_config = SettingsConfigDict(env_prefix="SCRAPER_")

    min_delay: float = Field(
        default=1.0, description="Minimum delay between requests (seconds)"
    )
    max_delay: float = Field(
        default=30.0, description="Maximum delay between requests (seconds)"
    )
    timeout: float = Field(
        default=30.0, description="HTTP request timeout (seconds)"
    )
    user_agent: str = Field(
        default=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        description="Default User-Agent header for HTTP requests",
    )


class AssetSettings(BaseSettings):
    """Global asset class toggles."""

    model_config = SettingsConfigDict(env_prefix="ASSET_")

    enabled_assets: List[str] = Field(
        default=["crypto", "stock", "bet"],
        description="Asset classes to activate (crypto, stock, bet)",
    )


class LoggingSettings(BaseSettings):
    """Logging configuration — structured log output and related options."""

    model_config = SettingsConfigDict(env_prefix="LOGGING_")

    structured_logging: bool = Field(
        default=False,
        description="Enable structured JSON logging via StructuredFormatter",
    )


class Settings(BaseSettings):
    """
    Root settings object that aggregates every sub-configuration.

    Environment variables are loaded from a ``.env`` file in the project root
    (if present) and can be overridden by actual environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    exchange: ExchangeSettings = Field(default_factory=ExchangeSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    data: DataSettings = Field(default_factory=DataSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    sentiment: SentimentSettings = Field(default_factory=SentimentSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    feature: FeatureSettings = Field(default_factory=FeatureSettings)
    backtesting: BacktestingSettings = Field(default_factory=BacktestingSettings)
    stock: StockSettings = Field(default_factory=StockSettings)
    betting: BettingSettings = Field(default_factory=BettingSettings)
    onchain: OnChainSettings = Field(default_factory=OnChainSettings)
    scraper: WebScraperSettings = Field(default_factory=WebScraperSettings)
    asset: AssetSettings = Field(default_factory=AssetSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    # ── Live-trading safety lock ─────────────────────────────────────────
    trading_mode: str = Field(
        default="paper",
        description="Trading mode: 'paper' or 'live'.  'live' requires "
        "LIVE_TRADING_CONFIRMED=true to take effect.",
    )
    live_trading_confirmed: str = Field(
        default="false",
        description="Must be set to 'true' (via LIVE_TRADING_CONFIRMED env var) "
        "to allow live trading when trading_mode='live'.",
    )

    @field_validator("trading_mode")
    @classmethod
    def validate_trading_mode(cls, v: str) -> str:
        if v not in ("paper", "live"):
            raise ValueError(
                f"TRADING_MODE must be 'paper' or 'live', got {v!r}"
            )
        return v

    @field_validator("live_trading_confirmed")
    @classmethod
    def validate_live_trading_confirmed(cls, v: str) -> str:
        if v not in ("true", "false"):
            raise ValueError(
                f"LIVE_TRADING_CONFIRMED must be 'true' or 'false', got {v!r}"
            )
        return v

    def validate_credentials(self) -> List[str]:
        """Validate that required credentials exist for enabled asset classes.

        Returns:
            List of warning messages for missing but non-critical credentials.
            Critical missing keys cause the bot to disable that lane.
        """
        warnings: List[str] = []
        enabled = [a.lower() for a in self.asset.enabled_assets]

        if "crypto" in enabled:
            if not self.exchange.api_key:
                msg = "Crypto enabled but EXCHANGE_API_KEY is empty — lane will fail"
                warnings.append(msg)
            if not self.exchange.api_secret:
                msg = "Crypto enabled but EXCHANGE_API_SECRET is empty — lane will fail"
                warnings.append(msg)

        if "stock" in enabled:
            if not self.stock.alpaca_api_key:
                msg = "Stock enabled but STOCK_ALPACA_API_KEY is empty — live trading unavailable"
                warnings.append(msg)

        if "bet" in enabled:
            if not self.betting.odds_api_key:
                msg = "Betting enabled but BETTING_ODDS_API_KEY is empty — data unavailable"
                warnings.append(msg)

        return warnings

    def validate(self) -> List[str]:
        """Validate all configuration values for correctness and safety.

        Checks:
          - ``exchange.supported_symbols`` is a non-empty list
          - API credentials for each enabled asset lane (warnings only —
            paper/sandbox mode works without them)
          - Data directories exist or can be created
          - Numerical parameters are in sensible ranges
          - ``asset.enabled_assets`` contains only valid type names

        Returns:
            List of warning messages for non-fatal issues (e.g. missing API
            keys, missing data directories).

        Raises:
            ValueError: If any required setting is invalid or out of range.
        """
        errors: List[str] = []
        warns: List[str] = []

        # ── 1. Exchange supported_symbols must be a non-empty list ──────
        if not self.exchange.supported_symbols:
            errors.append(
                "EXCHANGE_SUPPORTED_SYMBOLS must be a non-empty list, "
                f"got {self.exchange.supported_symbols!r}"
            )

        # ── 2. API credentials per lane (warnings — paper mode is fine) ─
        enabled = [a.lower() for a in self.asset.enabled_assets]

        if "crypto" in enabled:
            if not self.exchange.api_key:
                warns.append(
                    "Crypto enabled but EXCHANGE_API_KEY is empty — "
                    "live trading unavailable, paper mode only"
                )
            if not self.exchange.api_secret:
                warns.append(
                    "Crypto enabled but EXCHANGE_API_SECRET is empty — "
                    "live trading unavailable, paper mode only"
                )
            if (not self.exchange.api_key or not self.exchange.api_secret) \
                    and not self.exchange.sandbox_mode:
                warns.append(
                    "Sandbox mode is disabled but exchange API credentials "
                    "are missing — live trading will fail"
                )

        if "stock" in enabled:
            if not self.stock.alpaca_api_key:
                warns.append(
                    "Stock enabled but STOCK_ALPACA_API_KEY is empty — "
                    "live trading unavailable, paper mode only"
                )

        if "bet" in enabled:
            if not self.betting.odds_api_key:
                warns.append(
                    "Betting enabled but BETTING_ODDS_API_KEY is empty — "
                    "data unavailable, paper mode only"
                )

        # ── 3. Data directories exist or can be created ─────────────────
        data_dirs: List[Path] = [
            Path("data"),
            Path("models") / "saved",
            Path("reports"),
        ]
        for d in data_dirs:
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                warns.append(f"Could not create data directory {d}: {exc}")

        # ── 4. Numerical range validation ───────────────────────────────
        range_checks: List[Tuple[str, float, float, float]] = [
            ("TRADING_MAX_POSITION_SIZE",
             self.trading.max_position_size, 0.0, 1.0),
            ("TRADING_STOP_LOSS",
             self.trading.stop_loss, 0.0, 0.5),
            ("TRADING_TAKE_PROFIT",
             self.trading.take_profit, 0.0, 1.0),
            ("TRADING_MAX_DAILY_DRAWDOWN",
             self.trading.max_daily_drawdown, 0.0, 0.5),
        ]
        for name, value, lo, hi in range_checks:
            if not (lo <= value <= hi):
                errors.append(
                    f"{name} must be between {lo} and {hi}, got {value}"
                )

        # Cross-field validation
        if self.trading.stop_loss >= self.trading.take_profit:
            errors.append(
                f"TRADING_STOP_LOSS ({self.trading.stop_loss}) must be "
                f"less than TRADING_TAKE_PROFIT ({self.trading.take_profit})"
            )

        # ── 5. Asset types must be valid ────────────────────────────────
        valid_types = {"crypto", "stock", "bet"}
        for at in self.asset.enabled_assets:
            if at not in valid_types:
                errors.append(
                    f"ASSET_ENABLED_ASSETS contains invalid type {at!r}. "
                    f"Must be one of {valid_types}"
                )

        # ── 6. Live trading two-factor gate ──────────────────────────────
        if self.trading_mode == "live" and self.live_trading_confirmed != "true":
            errors.append(
                "LIVE_TRADING_CONFIRMED must be 'true' when TRADING_MODE='live'"
            )

        # ── 7. MongoDB authentication required for live trading ──────────
        if self.trading_mode == "live" and self.db.uri == "mongodb://localhost:27017":
            errors.append(
                "DB_URI is the unauthenticated default (mongodb://localhost:27017). "
                "Set DB_URI to a MongoDB Atlas connection string or an "
                "authenticated replica set URI for production use."
            )

        # ── Report results ──────────────────────────────────────────────
        if errors:
            raise ValueError("\n".join(errors))

        for msg in warns:
            warnings.warn(msg)

        return warns


# Module-level singleton -- import this everywhere.
settings = Settings()
