"""
Social media and news sentiment collector.

Aggregates posts from Reddit, Twitter / X, and news outlets,
then provides a simple sentiment summary for downstream ML models.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from omnitrade.config.settings import Settings
from omnitrade.utils.helpers import retry_on_exception
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Keyword lists used by the placeholder sentiment scorer
# ---------------------------------------------------------------------------
_BULLISH_KEYWORDS = frozenset(
    {
        "bull",
        "bullish",
        "moon",
        "pump",
        "long",
        "buy",
        "rally",
        "breakout",
        "green",
        "ath",
        "hodl",
        "accumulate",
        "undervalued",
        "uptrend",
    }
)

_BEARISH_KEYWORDS = frozenset(
    {
        "bear",
        "bearish",
        "dump",
        "short",
        "sell",
        "crash",
        "red",
        "overvalued",
        "downtrend",
        "rug",
        "scam",
        "liquidat",
        "capitulat",
    }
)


class SentimentCollector:
    """Collect and score social / news sentiment for crypto assets."""

    # ------------------------------------------------------------------ #
    # Initialisation
    # ------------------------------------------------------------------ #

    def __init__(self, settings: Settings) -> None:
        """Set up API clients for Reddit, Twitter, and NewsAPI.

        Credentials are read from the pydantic Settings object.
        """
        self._settings = settings

        # --- Reddit (praw) ---
        self._reddit_client_id: str = settings.sentiment.reddit_client_id
        self._reddit_secret: str = settings.sentiment.reddit_client_secret
        self._reddit_user_agent: str = "omnitrade:v1.0 (by /u/omnitrade)"
        self._reddit = None  # lazy init

        # --- Twitter / X (tweepy) ---
        self._twitter_bearer: str = settings.sentiment.twitter_bearer_token
        self._twitter_client = None  # lazy init

        # --- NewsAPI ---
        self._news_api_key: str = settings.sentiment.news_api_key
        self._news_client = None  # lazy init

        # --- Sentiment analyzer ---
        self._use_vader = getattr(settings.sentiment, "use_vader", True)
        self._vader = None
        if self._use_vader:
            self._vader = self._init_vader()

        logger.info(
            "SentimentCollector initialised (scorer=%s)",
            "VADER" if self._vader else "keyword",
        )

    @staticmethod
    def _init_vader():
        """Initialise VADER sentiment analyser. Returns None on failure."""
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            import nltk
            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
        except Exception:
            logger = get_logger(__name__)
            logger.warning("VADER not available — falling back to keyword scoring")
            return None

    # ------------------------------------------------------------------ #
    # Lazy client construction
    # ------------------------------------------------------------------ #

    def _get_reddit(self):  # -> praw.Reddit
        """Return a configured praw Reddit instance (created on first call)."""
        if self._reddit is not None:
            return self._reddit

        if not self._reddit_client_id or not self._reddit_secret:
            logger.warning("Reddit credentials not configured")
            return None

        try:
            import praw

            self._reddit = praw.Reddit(
                client_id=self._reddit_client_id,
                client_secret=self._reddit_secret,
                user_agent=self._reddit_user_agent,
                requestor_kwargs={"timeout": 15},
            )
            return self._reddit
        except Exception:
            logger.exception("Failed to initialise Reddit client")
            return None

    def _get_twitter(self):  # -> tweepy.Client
        """Return a configured tweepy v2 client (created on first call)."""
        if self._twitter_client is not None:
            return self._twitter_client

        if not self._twitter_bearer:
            logger.warning("Twitter bearer token not configured")
            return None

        try:
            import tweepy

            self._twitter_client = tweepy.Client(
                bearer_token=self._twitter_bearer,
                wait_on_rate_limit=True,
            )
            return self._twitter_client
        except Exception:
            logger.exception("Failed to initialise Twitter client")
            return None

    def _get_newsapi(self):  # -> newsapi.NewsApiClient
        """Return a configured NewsAPI client (created on first call)."""
        if self._news_client is not None:
            return self._news_client

        if not self._news_api_key:
            logger.warning("NewsAPI key not configured")
            return None

        try:
            from newsapi import NewsApiClient

            self._news_client = NewsApiClient(api_key=self._news_api_key)
            return self._news_client
        except Exception:
            logger.exception("Failed to initialise NewsAPI client")
            return None

    # ------------------------------------------------------------------ #
    # Reddit
    # ------------------------------------------------------------------ #

    def fetch_reddit_posts(
        self,
        subreddits: Optional[List[str]] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch recent posts from crypto-related subreddits.

        Parameters
        ----------
        subreddits:
            List of subreddit names (without ``r/``).  Defaults to a
            curated list of popular crypto subreddits.
        limit:
            Maximum number of posts to return **per subreddit**.

        Returns
        -------
        list[dict]
            Each dict contains ``title``, ``text``, ``score``,
            ``created``, ``subreddit``, ``num_comments``, ``url``.
        """
        if subreddits is None:
            subreddits = [
                "CryptoCurrency",
                "Bitcoin",
                "ethereum",
                "CryptoMarkets",
            ]

        reddit = self._get_reddit()
        if reddit is None:
            return []

        posts: List[Dict[str, Any]] = []

        for sub_name in subreddits:
            try:
                subreddit = reddit.subreddit(sub_name)

                for submission in subreddit.hot(limit=limit):
                    posts.append(
                        {
                            "title": submission.title,
                            "text": submission.selftext[:2000] if submission.selftext else "",
                            "score": submission.score,
                            "created": datetime.fromtimestamp(
                                submission.created_utc, tz=timezone.utc
                            ).isoformat(),
                            "subreddit": sub_name,
                            "num_comments": submission.num_comments,
                            "url": submission.url,
                        }
                    )

                logger.debug("Fetched %d posts from r/%s", limit, sub_name)

            except Exception:
                logger.exception("Failed to fetch posts from r/%s", sub_name)

        logger.info("Total Reddit posts collected: %d", len(posts))
        return posts

    # ------------------------------------------------------------------ #
    # Twitter / X
    # ------------------------------------------------------------------ #

    def fetch_twitter_mentions(
        self,
        query: str = "bitcoin OR crypto",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Search recent tweets matching *query*.

        Parameters
        ----------
        query:
            Twitter search query string.
        limit:
            Maximum number of tweets to return (capped at 100 per
            request by the v2 API).

        Returns
        -------
        list[dict]
            Each dict contains ``text``, ``created_at``,
            ``author_id``, ``retweet_count``, ``like_count``, ``id``.
        """
        client = self._get_twitter()
        if client is None:
            return []

        tweets: List[Dict[str, Any]] = []

        try:
            # Exclude retweets for cleaner signal
            full_query = f"({query}) -is:retweet lang:en"

            response = client.search_recent_tweets(
                query=full_query,
                max_results=min(limit, 100),
                tweet_fields=["created_at", "public_metrics", "author_id"],
            )

            if response.data:
                for tweet in response.data:
                    metrics = tweet.public_metrics or {}
                    tweets.append(
                        {
                            "id": str(tweet.id),
                            "text": tweet.text,
                            "created_at": (
                                tweet.created_at.isoformat()
                                if tweet.created_at
                                else None
                            ),
                            "author_id": str(tweet.author_id),
                            "retweet_count": metrics.get("retweet_count", 0),
                            "like_count": metrics.get("like_count", 0),
                        }
                    )

            logger.info("Fetched %d tweets for query '%s'", len(tweets), query)

        except Exception:
            logger.exception("Failed to fetch tweets for query '%s'", query)

        return tweets

    # ------------------------------------------------------------------ #
    # News
    # ------------------------------------------------------------------ #

    def fetch_news_articles(
        self,
        query: str = "cryptocurrency",
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch recent news articles matching *query*.

        Parameters
        ----------
        query:
            Search query for NewsAPI.
        limit:
            Maximum number of articles.

        Returns
        -------
        list[dict]
            Each dict contains ``title``, ``description``, ``url``,
            ``published``, ``source``.
        """
        client = self._get_newsapi()
        if client is None:
            return []

        articles: List[Dict[str, Any]] = []

        try:
            response = client.get_everything(
                q=query,
                language="en",
                sort_by="publishedAt",
                page_size=min(limit, 100),
            )

            for item in response.get("articles", []):
                articles.append(
                    {
                        "title": item.get("title", ""),
                        "description": item.get("description", ""),
                        "url": item.get("url", ""),
                        "published": item.get("publishedAt", ""),
                        "source": (item.get("source") or {}).get("name", ""),
                    }
                )

            logger.info(
                "Fetched %d news articles for query '%s'",
                len(articles),
                query,
            )

        except Exception:
            logger.exception("Failed to fetch news articles for '%s'", query)

        return articles

    # ------------------------------------------------------------------ #
    # Sentiment aggregation
    # ------------------------------------------------------------------ #

    def aggregate_sentiment(
        self,
        posts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compute a simple sentiment summary from a list of posts/articles.

        This is a keyword-based *placeholder* scorer.  Replace the
        inner scoring logic with a proper NLP model (e.g. FinBERT,
        VADER, or a fine-tuned transformer) for production use.

        Parameters
        ----------
        posts:
            Each item should have at least a ``"text"`` or ``"title"``
            key containing natural-language content.

        Returns
        -------
        dict
            ``avg_score``      -- mean sentiment score (--1 to +1).
            ``volume``         -- total number of posts scored.
            ``bullish_ratio``  -- fraction classified as bullish.
            ``bearish_ratio``  -- fraction classified as bearish.
            ``neutral_ratio``  -- fraction classified as neutral.
        """
        if not posts:
            return {
                "avg_score": 0.0,
                "volume": 0,
                "bullish_ratio": 0.0,
                "bearish_ratio": 0.0,
                "neutral_ratio": 0.0,
            }

        scores: List[float] = []
        bullish = 0
        bearish = 0
        neutral = 0

        for post in posts:
            text = " ".join(
                filter(
                    None,
                    [
                        post.get("title", ""),
                        post.get("text", ""),
                        post.get("description", ""),
                    ],
                )
            ).lower()

            score = self._score_text(text)
            scores.append(score)

            if score > 0.1:
                bullish += 1
            elif score < -0.1:
                bearish += 1
            else:
                neutral += 1

        total = len(scores)
        avg = sum(scores) / total if total else 0.0

        return {
            "avg_score": round(avg, 4),
            "volume": total,
            "bullish_ratio": round(bullish / total, 4) if total else 0.0,
            "bearish_ratio": round(bearish / total, 4) if total else 0.0,
            "neutral_ratio": round(neutral / total, 4) if total else 0.0,
        }

    # ------------------------------------------------------------------ #
    # Sentiment scoring
    # ------------------------------------------------------------------ #

    def _score_text(self, text: str) -> float:
        """Return a sentiment score in [-1.0, 1.0].

        Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) when
        available — handles negation, capitalization, punctuation, and emoji.
        Falls back to keyword counting if VADER is unavailable.
        """
        if self._vader is not None:
            return self._vader.polarity_scores(text)["compound"]
        return self._score_text_keyword(text)

    @staticmethod
    def _score_text_keyword(text: str) -> float:
        """Keyword-based sentiment scorer (fallback when VADER unavailable)."""
        text_lower = text.lower()
        words = set(text_lower.split())

        bull_hits = sum(1 for w in words if w in _BULLISH_KEYWORDS)
        bear_hits = sum(1 for w in words if w in _BEARISH_KEYWORDS)

        # Substring match for stem-only keywords (e.g., "liquidat" → "liquidation")
        for stem in ("liquidat", "capitulat"):
            if stem in text_lower and stem not in words:
                bear_hits += 1

        total_hits = bull_hits + bear_hits
        if total_hits == 0:
            return 0.0

        return (bull_hits - bear_hits) / total_hits
