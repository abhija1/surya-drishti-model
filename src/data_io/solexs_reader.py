from astropy.io import fits
from astropy.table import Table
import pandas as pd
import numpy as np
import gzip, shutil, os, glob, zipfile

def read_solexs_lightcurve(fits_path):
    with fits.open(fits_path) as hdul:
        table = Table(hdul[1].data)
        df = table.to_pandas()

    df['time'] = pd.to_datetime(df['TIME'], unit='s', utc=True)
    df = df.rename(columns={'COUNTS': 'sxr_flux'})
    df['sxr_flux'] = df['sxr_flux'].replace(0.0, np.nan)
    df = df[['time', 'TIME', 'sxr_flux']].copy()
    df = df.sort_values('time').reset_index(drop=True)
    return df


def extract_and_read_zip(zip_path, output_dir='/tmp/solexs_extracted'):
    os.makedirs(output_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as z:
        lc_files = [f for f in z.namelist()
                    if 'SDD2' in f and f.endswith('.lc.gz')]
        if not lc_files:
            print(f"No SDD2 .lc.gz found in {zip_path}")
            return None
        target = lc_files[0]
        z.extract(target, output_dir)
        gz_path = os.path.join(output_dir, target)

    fits_path = gz_path.replace('.gz', '')
    with gzip.open(gz_path, 'rb') as f_in:
        with open(fits_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    df = read_solexs_lightcurve(fits_path)
    print(f"Loaded {len(df)} rows from {os.path.basename(zip_path)}")
    print(f"  Time range: {df['time'].min()} → {df['time'].max()}")
    print(f"  Max SXR counts: {df['sxr_flux'].max():.1f} cts/sec")
    return df


def load_all_solexs(zip_folder):
    zip_files = sorted(glob.glob(os.path.join(zip_folder, '*.zip')))
    print(f"Found {len(zip_files)} SoLEXS zip files")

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

    SOLEXS_FOLDER = '/mnt/d/Solar Flare Data/SoLEXS'

    df = load_all_solexs(zip_folder=SOLEXS_FOLDER)

    if df is not None:
        print(df.head(10))
        print(df.describe())

        plt.figure(figsize=(14, 4))
        plt.plot(df['time'], df['sxr_flux'], color='#00C2E0', lw=0.8)
        plt.yscale('log')
        plt.xlabel('Time (UTC)')
        plt.ylabel('SXR Counts (cts/sec)')
        plt.title('SoLEXS Soft X-ray Light Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        os.makedirs('reports', exist_ok=True)
        plt.savefig('reports/solexs_plot.png', dpi=150)
        print("\nPlot saved to reports/solexs_plot.png")