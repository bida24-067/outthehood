"""Build features from raw forex data (CI step)."""

import os
import pandas as pd
from src.feature_engineering import FeatureEngineer


def main():
    target_horizon = int(os.getenv("TARGET_HORIZON", "4"))

    df = pd.read_parquet("./data/raw/EUR_USD_H1.parquet")
    engineer = FeatureEngineer(target_horizon=target_horizon)
    features = engineer.build_features(df)
    feature_cols = engineer.get_feature_columns(features)

    os.makedirs("./data/processed", exist_ok=True)
    features.to_parquet("./data/processed/EUR_USD_H1_features.parquet", index=False)

    print(f"Features: {len(feature_cols)} columns, {len(features)} rows")
    print(f"Feature columns: {feature_cols}")


if __name__ == "__main__":
    main()