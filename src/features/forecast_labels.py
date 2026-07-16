import pandas as pd
import numpy as np
import os

def make_forecast_labels(df, threshold=100):
    print("Creating forecast labels...")

    # 1 hour ahead = 3600 seconds
    df['label_1h'] = (
        df['sxr_flux']
        .rolling(3600, min_periods=1)
        .max()
        .shift(-3600)
        .gt(threshold)
        .astype(int)
    )

    # 6 hours ahead = 21600 seconds
    df['label_6h'] = (
        df['sxr_flux']
        .rolling(21600, min_periods=1)
        .max()
        .shift(-21600)
        .gt(threshold)
        .astype(int)
    )

    # 24 hours ahead = 86400 seconds
    df['label_24h'] = (
        df['sxr_flux']
        .rolling(86400, min_periods=1)
        .max()
        .shift(-86400)
        .gt(threshold)
        .astype(int)
    )

    print(f"1h  flares: {df['label_1h'].sum():,}  ({100*df['label_1h'].mean():.1f}%)")
    print(f"6h  flares: {df['label_6h'].sum():,}  ({100*df['label_6h'].mean():.1f}%)")
    print(f"24h flares: {df['label_24h'].sum():,} ({100*df['label_24h'].mean():.1f}%)")

    return df


if __name__ == '__main__':
    print("Loading features...")
    df = pd.read_parquet('data/features/features.parquet')
    print(f"Loaded {len(df)} rows")

    df = make_forecast_labels(df, threshold=100)

    # Drop rows where any label is NaN
    df = df.dropna(subset=['label_1h', 'label_6h', 'label_24h'])
    print(f"After dropna: {df.shape}")

    os.makedirs('data/features', exist_ok=True)
    df.to_parquet('data/features/forecast_features.parquet', index=False)
    print("Saved to data/features/forecast_features.parquet")

    # Show distribution
    print("\nLabel distribution:")
    print(f"label_1h  — 0: {(df['label_1h']==0).sum():,}  1: {(df['label_1h']==1).sum():,}")
    print(f"label_6h  — 0: {(df['label_6h']==0).sum():,}  1: {(df['label_6h']==1).sum():,}")
    print(f"label_24h — 0: {(df['label_24h']==0).sum():,}  1: {(df['label_24h']==1).sum():,}")