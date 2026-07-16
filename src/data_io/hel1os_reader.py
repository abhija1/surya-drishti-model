from astropy.io import fits
from astropy.table import Table
import pandas as pd
import numpy as np
import os, glob, zipfile

def read_helios_lightcurve(fits_path, energy_band_hdu=5):
    with fits.open(fits_path) as hdul:
        table = Table(hdul[energy_band_hdu].data)
        df = table.to_pandas()
    df['time'] = pd.to_datetime(df['ISOT'], format='%Y-%m-%dT%H:%M:%S.%f', utc=True)
    df = df.rename(columns={'CTR': 'hxr_flux', 'STAT_ERR': 'hxr_error'})
    df['hxr_flux'] = df['hxr_flux'].replace(0.0, np.nan)
    df = df[['time', 'MJD', 'hxr_flux', 'hxr_error']].copy()
    df = df.sort_values('time').reset_index(drop=True)
    return df

def extract_and_read_zip(zip_path, output_dir='/tmp/helios_extracted'):
    os.makedirs(output_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        lc_files = [f for f in z.namelist() if 'lightcurve_czt1.fits' in f]
        if not lc_files:
            print(f"No lightcurve_czt1.fits found in {zip_path}")
            return None
        target = lc_files[0]
        z.extract(target, output_dir)
        extracted_path = os.path.join(output_dir, target)
    df = read_helios_lightcurve(extracted_path, energy_band_hdu=5)
    print(f"Loaded {len(df)} rows from {os.path.basename(zip_path)}")
    print(f"  Time range: {df['time'].min()} → {df['time'].max()}")
    print(f"  Max HXR flux: {df['hxr_flux'].max():.1f} cts/sec")
    return df

def load_all_helios(zip_folder):
    zip_files = sorted(glob.glob(os.path.join(zip_folder, '*.zip')))
    print(f"Found {len(zip_files)} HEL1OS zip files")
    dfs = []
    for zf in zip_files:
        df = extract_and_read_zip(zf)
        if df is not None:
            dfs.append(df)
    if not dfs:
        return None
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values('time').reset_index(drop=True)
    combined = combined.drop_duplicates(subset='time')
    print(f"\nTotal combined: {len(combined)} rows")
    print(f"Full range: {combined['time'].min()} → {combined['time'].max()}")
    return combined

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    HELIOS_FOLDER = '/mnt/d/Solar Flare Data/HEL1OS'

    df = load_all_helios(zip_folder=HELIOS_FOLDER)

    if df is not None:
        print(df.head(10))
        print(df.describe())
        plt.figure(figsize=(14, 4))
        plt.plot(df['time'], df['hxr_flux'], color='#F5A623', lw=0.8)
        plt.yscale('log')
        plt.xlabel('Time (UTC)')
        plt.ylabel('HXR Count Rate (cts/sec)')
        plt.title('HEL1OS Hard X-ray Light Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        os.makedirs('reports', exist_ok=True)
        plt.savefig('reports/helios_plot.png', dpi=150)
        print("\nPlot saved to reports/helios_plot.png")