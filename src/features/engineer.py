import pandas as pd
import numpy as np
import os

def engineer_features(df):
    print("Engineering features...")

    df['sxr_deriv1'] = df['sxr_flux'].diff()
    df['hxr_deriv1'] = df['hxr_flux'].diff()
    df['sxr_deriv2'] = df['sxr_deriv1'].diff()

    for w in [60, 300, 1800]:
        df[f'sxr_mean_{w}']  = df['sxr_flux'].rolling(w, min_periods=1).mean()
        df[f'sxr_std_{w}']   = df['sxr_flux'].rolling(w, min_periods=1).std()
        df[f'sxr_max_{w}']   = df['sxr_flux'].rolling(w, min_periods=1).max()
        df[f'hxr_mean_{w}']  = df['hxr_flux'].rolling(w, min_periods=1).mean()
        df[f'hxr_std_{w}']   = df['hxr_flux'].rolling(w, min_periods=1).std()

    df['hxr_sxr_ratio'] = df['hxr_flux'] / (df['sxr_flux'] + 1e-9)

    for lag in [60, 300, 900, 1800]:
        df[f'sxr_lag_{lag}'] = df['sxr_flux'].shift(lag)
        df[f'hxr_lag_{lag}'] = df['hxr_flux'].shift(lag)

    df['sxr_log'] = np.log1p(df['sxr_flux'].fillna(0))
    df['hxr_log'] = np.log1p(df['hxr_flux'].fillna(0))

    df['hour']        = df['time'].dt.hour
    df['day_of_week'] = df['time'].dt.dayofweek

    print(f"Features added. Shape: {df.shape}")
    return df


def make_labels(df, threshold=100, horizon=300):
    df['label'] = (
        df['sxr_flux']
        .rolling(horizon)
        .max()
        .shift(-horizon)
        .gt(threshold)
        .astype(int)
    )
    flare_count = df['label'].sum()
    total = df['label'].notna().sum()
    print(f"Labels created — Flares: {flare_count} / {total} ({100*flare_count/total:.2f}%)")
    return df


if __name__ == '__main__':
    print("Loading synced data...")
    df = pd.read_parquet('data/processed/synced_data.parquet')
    print(f"Loaded {len(df)} rows")

    df = engineer_features(df)
    df = make_labels(df, threshold=100, horizon=300)

    df = df.dropna(subset=['sxr_flux', 'hxr_flux', 'label'])
    print(f"After dropna: {df.shape}")

    os.makedirs('data/features', exist_ok=True)
    df.to_parquet('data/features/features.parquet', index=False)
    print("Saved to data/features/features.parquet")
    print(f"\nColumns: {list(df.columns)}")