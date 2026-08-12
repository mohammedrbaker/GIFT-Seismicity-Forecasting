"""
temporal_split.py — Temporal Dataset Splitting
===============================================
Splits the chronological seismic catalog into:
  - Training (first 70% of timeline)
  - Validation (next 15% of timeline)
  - Test (final 15% of timeline)

Prevents temporal data leakage. Outputs index files specifying event IDs and
segment-date records belonging to each split.

"""

import argparse
import json
import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_temporal_splits(
    catalog_path: Path,
    features_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> None:
    """
    Computes split date boundaries and writes split description indices.
    """
    logger.info(f"Loading files for splitting: {catalog_path.name}")
    
    catalog_df = pd.read_csv(catalog_path)
    catalog_df['datetime'] = pd.to_datetime(catalog_df['datetime'])
    catalog_df = catalog_df.sort_values('datetime').reset_index(drop=True)

    features_df = pd.read_csv(features_path)
    features_df['window_end_date'] = pd.to_datetime(features_df['window_end_date'])

    # Determine timeline boundaries
    min_date = catalog_df['datetime'].min()
    max_date = catalog_df['datetime'].max()
    total_duration = max_date - min_date

    train_end_date = min_date + total_duration * train_ratio
    val_end_date = train_end_date + total_duration * val_ratio

    logger.info(f"Timeline splits calculated:")
    logger.info(f"  Train      : {min_date.date()} to {train_end_date.date()}")
    logger.info(f"  Validation : {train_end_date.date()} to {val_end_date.date()}")
    logger.info(f"  Test       : {val_end_date.date()} to {max_date.date()}")

    # 1. Split event IDs
    train_events = catalog_df[catalog_df['datetime'] <= train_end_date]['event_id'].tolist()
    val_events = catalog_df[(catalog_df['datetime'] > train_end_date) & (catalog_df['datetime'] <= val_end_date)]['event_id'].tolist()
    test_events = catalog_df[catalog_df['datetime'] > val_end_date]['event_id'].tolist()

    # 2. Split sliding window features end-dates
    train_feature_dates = features_df[features_df['window_end_date'] <= train_end_date]['window_end_date'].dt.strftime('%Y-%m-%d').unique().tolist()
    val_feature_dates = features_df[(features_df['window_end_date'] > train_end_date) & (features_df['window_end_date'] <= val_end_date)]['window_end_date'].dt.strftime('%Y-%m-%d').unique().tolist()
    test_feature_dates = features_df[features_df['window_end_date'] > val_end_date]['window_end_date'].dt.strftime('%Y-%m-%d').unique().tolist()

    split_meta = {
        'metadata': {
            'catalog_source': str(catalog_path),
            'features_source': str(features_path),
            'min_date': str(min_date),
            'train_end_date': str(train_end_date),
            'val_end_date': str(val_end_date),
            'max_date': str(max_date),
        },
        'train': {
            'event_count': len(train_events),
            'dates_count': len(train_feature_dates),
            'feature_dates': train_feature_dates,
        },
        'val': {
            'event_count': len(val_events),
            'dates_count': len(val_feature_dates),
            'feature_dates': val_feature_dates,
        },
        'test': {
            'event_count': len(test_events),
            'dates_count': len(test_feature_dates),
            'feature_dates': test_feature_dates,
        }
    }

    # Save mapping file
    region = catalog_df['region'].iloc[0]
    out_file = output_dir / f"split_indices_{region}.json"
    
    with open(out_file, 'w') as f:
        json.dump(split_meta, f, indent=4)

    logger.info(f"Successfully generated temporal split index file: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Create temporal split index mappings")
    parser.add_argument("--catalog_file", type=str, required=True)
    parser.add_argument("--features_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/06_Train_Val_Test_Splits")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    create_temporal_splits(
        catalog_path=Path(args.catalog_file),
        features_path=Path(args.features_file),
        output_dir=out_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )


if __name__ == "__main__":
    main()