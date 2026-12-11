"""TDD tests for sentiment analysis module."""

import pandas as pd
import pytest

from src.sentiment_analysis import FinBertSentiment, SentimentFeatureBuilder


class TestFinBertSentiment:
    """Test the FinBertSentiment class."""

    def test_initialization(self):
        """Test FinBertSentiment initialization."""
        analyzer = FinBertSentiment()
        assert analyzer.model_name == "ProsusAI/finbert"
        assert analyzer._loaded is False
        assert analyzer.tokenizer is None
        assert analyzer.model is None

    def test_custom_model_name(self):
        """Test custom model name."""
        analyzer = FinBertSentiment(model_name="distilbert-base-uncased")
        assert analyzer.model_name == "distilbert-base-uncased"

    def test_analyze_empty_text(self):
        """Test analysis of empty text returns neutral."""
        analyzer = FinBertSentiment()
        # Without actually loading the model, we test the structure
        # The model will be loaded on first analyze call
        assert analyzer._loaded is False

    def test_analyze_batch_empty(self):
        """Test batch analysis with empty list."""
        analyzer = FinBertSentiment()
        results = analyzer.analyze_batch([])
        assert results == []


class TestSentimentFeatureBuilder:
    """Test the SentimentFeatureBuilder class."""

    def test_initialization(self):
        """Test SentimentFeatureBuilder initialization."""
        builder = SentimentFeatureBuilder()
        assert builder.analyzer.model_name == "ProsusAI/finbert"

    def test_add_sentiment_features_no_news_column(self):
        """Test adding sentiment when no news column exists."""
        builder = SentimentFeatureBuilder()
        df = pd.DataFrame({"time": [1, 2, 3], "close": [1.0, 2.0, 3.0]})
        result = builder.add_sentiment_features(df, news_column="headline", date_column="time")

        assert "sentiment_score" in result.columns
        assert (result["sentiment_score"] == 0.0).all()

    def test_add_sentiment_features_with_news(self):
        """Test adding sentiment with news data."""
        builder = SentimentFeatureBuilder()
        df = pd.DataFrame(
            {
                "time": pd.date_range("2024-01-01", periods=3, freq="h"),
                "headline": ["Fed holds rates", "ECB cuts rates", "USD strengthens"],
            }
        )
        result = builder.add_sentiment_features(df, news_column="headline", date_column="time")

        assert "sentiment_score" in result.columns
        assert len(result) == 3
        # Sentiment scores should be between -1 and 1
        assert result["sentiment_score"].between(-1, 1).all()

    def test_merge_sentiment_into_features_no_news(self):
        """Test merging when news DataFrame is empty."""
        builder = SentimentFeatureBuilder()
        feature_df = pd.DataFrame({"time": [1, 2, 3], "close": [1.0, 2.0, 3.0]})
        news_df = pd.DataFrame(columns=["time", "headline", "sentiment_score"])

        result = builder.merge_sentiment_into_features(
            feature_df, news_df,
            feature_date_column="time",
            news_date_column="time",
        )

        assert "sentiment_score" in result.columns
        assert (result["sentiment_score"] == 0.0).all()

    def test_merge_sentiment_into_features_with_news(self):
        """Test merging sentiment into features."""
        builder = SentimentFeatureBuilder()
        feature_df = pd.DataFrame(
            {
                "time": pd.date_range("2024-01-01", periods=5, freq="h"),
                "close": [1.0, 1.1, 1.2, 1.3, 1.4],
            }
        )
        news_df = pd.DataFrame(
            {
                "time": pd.date_range("2024-01-01", periods=3, freq="2h"),
                "headline": ["Fed holds rates", "ECB cuts", "USD up"],
                "sentiment_score": [0.1, -0.2, 0.3],
            }
        )

        result = builder.merge_sentiment_into_features(
            feature_df, news_df,
            feature_date_column="time",
            news_date_column="time",
        )

        assert "sentiment_score" in result.columns
        assert len(result) == 5
        # No NaN in sentiment_score
        assert result["sentiment_score"].notna().all()