"""
feature_engineer.py — Rolling Catalog Feature Engineering
=========================================================
Computes spatiotemporal rolling statistics per fault segment over multiple
time windows (30, 90, and 180 days).

Features computed:
  - event_rate (events/day)
  - mean_magnitude, max_magnitude
  - b_value (using standard MLE: b = log10(e) / (mean_M - Mc))
  - mean_inter_event_time, cv_inter_event_time
  - mean_depth, spatial_dispersion (std of coordinates)

Features are computed using sliding windows to prevent data leakage.

"""

import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_b_value(magnitudes: pd.Series, mc: float = 3.0) -> float:
    """Estimates the Gutenberg-Richter b-value using MLE."""
    mean_m = magnitudes.mean()
    if pd.isna(mean_m) or mean_m <= mc:
        return 1.0  # Fallback to standard global average
    return np.log10(np.e) / (mean_m - mc)


def engineer_features(
    cleaned_catalog_path: Path,
    output_dir: Path,
    mc: float = 3.0,
    slide_step_days: int = 7,
) -> Path:
    """
    Computes rolling seismicity metrics.
    """
    logger.info(f"Computing rolling features from catalog: {cleaned_catalog_path}")
    df = pd.read_csv(cleaned_catalog_path)
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Determine regional timeline
    start_date = df['datetime'].min().normalize()
    end_date = df['datetime'].max().normalize()

    # Time series of windows
    date_range = pd.date_range(
        start=start_date + pd.Timedelta(days=180),  # Warm-up window
        end=end_date,
        freq=f"{slide_step_days}D"
    )

    windows = [30, 90, 180]
    segment_ids = df['segment_id'].unique()
    
    records = []

    # Iterate over sliding window end-dates
    for end_dt in date_range:
        for seg_id in segment_ids:
            # Segment catalog subset
            seg_df = df[(df['segment_id'] == seg_id) & (df['datetime'] <= end_dt)]
            
            row = {
                'segment_id': seg_id,
                'window_end_date': end_dt,
            }

            for w in windows:
                w_start = end_dt - pd.Timedelta(days=w)
                w_df = seg_df[seg_df['datetime'] > w_start]
                n_events = len(w_df)

                # Feature calculations
                row[f'event_rate_{w}d'] = n_events / w
                row[f'mean_magnitude_{w}d'] = w_df['magnitude'].mean() if n_events > 0 else 0.0
                row[f'max_magnitude_{w}d'] = w_df['magnitude'].max() if n_events > 0 else 0.0
                row[f'b_value_{w}d'] = compute_b_value(w_df['magnitude'], mc) if n_events > 5 else 1.0
                
                if n_events > 1:
                    row[f'mean_iet_{w}d'] = w_df['inter_event_time_sec'].mean()
                    std_iet = w_df['inter_event_time_sec'].std()
                    row[f'cv_iet_{w}d'] = std_iet / (row[f'mean_iet_{w}d'] + 1e-9)
                    row[f'spatial_disp_{w}d'] = np.sqrt(
                        w_df['latitude'].var() + w_df['longitude'].var()
                    )
                else:
                    row[f'mean_iet_{w}d'] = 0.0
                    row[f'cv_iet_{w}d'] = 0.0
                    row[f'spatial_disp_{w}d'] = 0.0

                row[f'mean_depth_{w}d'] = w_df['depth_km'].mean() if n_events > 0 else 0.0

            records.append(row)

    feat_df = pd.DataFrame(records)
    
    # Fill remaining NaNs with 0
    feat_df = feat_df.fillna(0.0)

    # Save to disk
    region = df['region'].iloc[0]
    out_path = output_dir / f"features_{region}.csv"
    feat_df.to_csv(out_path, index=False)
    
    logger.info(f"Feature engineering completed. Saved {len(feat_df)} rows to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Engineer rolling seismic catalog features")
    parser.add_argument("--catalog_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/processed_catalogs")
    parser.add_argument("--mc", type=float, default=3.0, help="Magnitude completeness cutoff threshold")
    parser.add_argument("--step_days", type=int, default=7, help="Slide step days")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engineer_features(
        cleaned_catalog_path=Path(args.catalog_file),
        output_dir=out_dir,
        mc=args.mc,
        slide_step_days=args.step_days
    )


if __name__ == "__main__":
    main()