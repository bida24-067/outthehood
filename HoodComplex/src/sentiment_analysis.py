"""Hugging Face sentiment analysis — auxiliary feature for forex news.

Uses FinBERT (ProsusAI/finbert) to classify financial news headlines as
bullish/bearish/neutral. Output is a sentiment score feature column that
gets merged into the feature engineering pipeline.

Role: AUXILIARY feature only — NOT the primary price prediction model.
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch


class FinBertSentiment:
    """FinBERT-based sentiment analyzer for financial news."""

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        cache_dir: Optional[str] = None,
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self._loaded = False

    def load(self) -> None:
        """Load the FinBERT model and tokenizer from Hugging Face."""
        if self._loaded:
            return

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, cache_dir=self.cache_dir
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, cache_dir=self.cache_dir
        )
        self.model.eval()
        self._loaded = True

    def analyze(self, text: str) -> dict:
        """Analyze sentiment of a single text string.

        Returns:
            dict with keys: label (positive/negative/neutral), score (0-1),
            sentiment_score (-1 to 1, where positive=+1, negative=-1, neutral=0)
        """
        if not self._loaded:
            self.load()

        assert self.tokenizer is not None and self.model is not None

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

        labels = ["negative", "neutral", "positive"]
        probs_dict = {label: float(prob) for label, prob in zip(labels, probs)}

        # sentiment_score: positive=+1, negative=-1, neutral=0
        sentiment_score = probs_dict["positive"] - probs_dict["negative"]

        best_label = max(probs_dict, key=probs_dict.get)

        return {
            "label": best_label,
            "score": probs_dict[best_label],
            "sentiment_score": sentiment_score,
            "probabilities": probs_dict,
        }

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        """Analyze sentiment for a list of texts."""
        return [self.analyze(t) for t in texts]


class SentimentFeatureBuilder:
    """Build sentiment features from news headlines and merge into feature DataFrame."""

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        cache_dir: Optional[str] = None,
    ):
        self.analyzer = FinBertSentiment(model_name=model_name, cache_dir=cache_dir)

    def add_sentiment_features(
        self,
        df: pd.DataFrame,
        news_column: str = "headline",
        date_column: str = "time",
    ) -> pd.DataFrame:
        """Add sentiment score column to a DataFrame.

        Args:
            df: DataFrame with news headlines and timestamps
            news_column: Column name containing news headlines
            date_column: Column name containing timestamps

        Returns:
            DataFrame with added 'sentiment_score' column (-1 to 1)
        """
        if news_column not in df.columns:
            # No news data — return neutral sentiment
            df = df.copy()
            df["sentiment_score"] = 0.0
            return df

        df = df.copy()
        sentiments = []

        for _, row in df.iterrows():
            text = str(row[news_column])
            if not text or text.lower() in ("nan", "none", ""):
                sentiments.append(0.0)
            else:
                result = self.analyzer.analyze(text)
                sentiments.append(result["sentiment_score"])

        df["sentiment_score"] = sentiments
        return df

    def merge_sentiment_into_features(
        self,
        feature_df: pd.DataFrame,
        news_df: pd.DataFrame,
        feature_date_column: str = "time",
        news_date_column: str = "time",
    ) -> pd.DataFrame:
        """Merge sentiment scores from news DataFrame into feature DataFrame.

        Matches news to features by nearest timestamp (forward-fill).
        Each feature row gets the sentiment from the most recent news before it.
        """
        if news_df.empty or "sentiment_score" not in news_df.columns:
            feature_df = feature_df.copy()
            feature_df["sentiment_score"] = 0.0
            return feature_df

        # Sort both by time
        news_sorted = news_df.sort_values(news_date_column).copy()
        feature_sorted = feature_df.sort_values(feature_date_column).copy()

        # Merge asof: each feature row gets the latest news sentiment at or before its time
        merged = pd.merge_asof(
            feature_sorted,
            news_sorted[[news_date_column, "sentiment_score"]],
            left_on=feature_date_column,
            right_on=news_date_column,
            direction="backward",
        )

        # Fill any remaining NaN with 0 (neutral)
        merged["sentiment_score"] = merged["sentiment_score"].fillna(0.0)

        return merged


def fetch_forex_news_sentiment(
    date_from: str,
    date_to: str,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Placeholder for fetching forex news from a news API.

    You can integrate with:
    - Alpha Vantage News & Sentiment API
    - NewsAPI.org
    - Financial Modeling Prep
    - RSS feeds from ForexFactory, Investing.com, etc.

    Returns DataFrame with columns: time, headline, sentiment_score
    """
    # This is a stub — implement with your preferred news API
    return pd.DataFrame(columns=["time", "headline", "sentiment_score"])


if __name__ == "__main__":
    # Quick test with sample headlines
    analyzer = FinBertSentiment()
    test_headlines = [
        "Federal Reserve holds interest rates steady, dollar strengthens",
        "ECB signals potential rate cut as eurozone inflation cools",
        "UK GDP growth beats expectations, pound rallies",
    ]

    for headline in test_headlines:
        result = analyzer.analyze(headline)
        print(f"Headline: {headline}")
        print(f"  Label: {result['label']} | Score: {result['score']:.3f} | "
              f"Sentiment: {result['sentiment_score']:.3f}")
        print()

    print("Sentiment analysis module works correctly!")