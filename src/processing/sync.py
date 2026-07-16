import pandas as pd
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_io'))
from solexs_reader import load_all_solexs
from hel1os_reader import load_all_helios

def sync_instruments(solexs_df, helios_df):
    # Fix timestamp precision mismatch
    solexs_df['time'] = solexs_df['time'].dt.round('1s').astype('datetime64[us, UTC]')
    helios_df['time'] = helios_df['time'].dt.round('1s').astype('datetime64[us, UTC]')

    merged = pd.merge_asof(
        solexs_df.sort_values('time'),
        helios_df[['time', 'hxr_flux', 'hxr_error']].sort_values('time'),
        on='time',
        tolerance=pd.Timedelta('2s'),
        direction='nearest'
    )

    merged['sxr_flux'] = merged['sxr_flux'].ffill(limit=30)
    merged['hxr_flux'] = merged['hxr_flux'].ffill(limit=30)

    print(f"Synced dataset: {len(merged)} rows")
    print(f"SXR coverage: {merged['sxr_flux'].notna().sum()} non-null")
    print(f"HXR coverage: {merged['hxr_flux'].notna().sum()} non-null")
    return merged

if __name__ == '__main__':
    SOLEXS_FOLDER = '/mnt/d/Solar Flare Data/SoLEXS'
    HELIOS_FOLDER = '/mnt/d/Solar Flare Data/HEL1OS'

    print("Loading SoLEXS...")
    sxr = load_all_solexs(zip_folder=SOLEXS_FOLDER)

    print("\nLoading HEL1OS...")
    hxr = load_all_helios(zip_folder=HELIOS_FOLDER)

    print("\nSyncing...")
    merged = sync_instruments(sxr, hxr)

    os.makedirs('data/processed', exist_ok=True)
    merged.to_parquet('data/processed/synced_data.parquet', index=False)
    print("\nSaved to data/processed/synced_data.parquet")
    print(merged.head(10))
    print(f"\nFinal shape: {merged.shape}")
    print(f"Columns: {list(merged.columns)}")