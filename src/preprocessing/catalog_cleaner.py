"""
catalog_cleaner.py — Seismic Catalog Preprocessing
==================================================
Reads, cleans, and standardises seismic catalog data from multiple raw source
files. Maps geographic coordinates to fault segment IDs using bounding box grids.

Supported source files:
  - Earthquake_Türkiye.xlsx
  - Japan earthquakes 2001–2018.csv
  - katalog_gempa_Endonezya.csv
  - Philippine_Earthquakes_USGS.csv (held out for validation)
  - earthquake_1995-2023_Genel.csv

"""

import os
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Configured boundary boxes for fault zones per region to assign segment IDs
REGIONAL_SEGMENTS = {
    "turkey": {
        "bounds": [26.0, 45.0, 35.0, 42.0],  # Min Lon, Max Lon, Min Lat, Max Lat
        "grid": (5, 3),                      # 15 segments (strike-slip system)
    },
    "japan": {
        "bounds": [130.0, 145.0, 30.0, 45.0],
        "grid": (6, 6),                      # 36 segments (subduction zones)
    },
    "indonesia": {
        "bounds": [95.0, 141.0, -11.0, 6.0],
        "grid": (8, 4),                      # 32 segments
    },
    "philippines": {
        "bounds": [117.0, 127.0, 5.0, 20.0],
        "grid": (4, 4),                      # 16 segments
    },
    "california": {
        "bounds": [-122.5, -114.0, 32.0, 36.5],
        "grid": (4, 4),                      # 16 segments (strike-slip system)
    },
    "chile": {
        "bounds": [-78.0, -66.0, -45.0, -15.0],
        "grid": (8, 5),                      # 40 segments (subduction system)
    },
    "global": {
        "bounds": [-180.0, 180.0, -90.0, 90.0],
        "grid": (20, 10),
    }
}


def get_segment_id(lon: float, lat: float, region: str) -> int:
    """
    Computes a deterministic segment ID based on coordinate grid cell mapping.
    
    If coordinates fall outside boundary box, maps to boundary edges.
    """
    cfg = REGIONAL_SEGMENTS.get(region, REGIONAL_SEGMENTS["global"])
    min_lon, max_lon, min_lat, max_lat = cfg["bounds"]
    cols, rows = cfg["grid"]

    # Clamp coordinates to boundaries
    lon = max(min_lon, min(max_lon, lon))
    lat = max(min_lat, min(max_lat, lat))

    # Compute grid cell indices
    col_width = (max_lon - min_lon) / cols
    row_height = (max_lat - min_lat) / rows

    col_idx = int((lon - min_lon) / col_width)
    row_idx = int((lat - min_lat) / row_height)

    # Prevent boundary overflow
    col_idx = min(col_idx, cols - 1)
    row_idx = min(row_idx, rows - 1)

    # Return a unique 1D ID
    return row_idx * cols + col_idx


def clean_catalog(
    filepath: Path,
    region: str,
    output_dir: Path,
    min_magnitude: float = 3.0,
    start_date: str = '2014-01-01',
) -> Path:
    """
    Cleans and standardises a raw earthquake catalog file.
    """
    logger.info(f"Cleaning catalog for region: {region} from file: {filepath}")

    if not filepath.exists():
        raise FileNotFoundError(f"Source file not found: {filepath}")

    # Load file
    ext = filepath.suffix.lower()
    if ext == '.xlsx':
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)

    logger.info(f"Loaded raw dataset with {len(df)} rows.")

    # Merge tgl and ot if present (BMKG Indonesia format)
    if 'tgl' in df.columns and 'ot' in df.columns:
        df['datetime'] = df['tgl'].astype(str) + ' ' + df['ot'].astype(str)

    # Column mapping lookup to handle source variations (prioritize exact match to prevent duplicates)
    col_mapping = {}
    mapped_targets = set()
    
    # 1. Exact match check
    for col in df.columns:
        c_lower = col.lower()
        if c_lower in ['date', 'time', 'datetime', 'timestamp']:
            if 'datetime' not in mapped_targets:
                col_mapping[col] = 'datetime'
                mapped_targets.add('datetime')
        elif c_lower in ['latitude', 'lat']:
            if 'latitude' not in mapped_targets:
                col_mapping[col] = 'latitude'
                mapped_targets.add('latitude')
        elif c_lower in ['longitude', 'lon']:
            if 'longitude' not in mapped_targets:
                col_mapping[col] = 'longitude'
                mapped_targets.add('longitude')
        elif c_lower in ['depth', 'depth_km', 'dep']:
            if 'depth_km' not in mapped_targets:
                col_mapping[col] = 'depth_km'
                mapped_targets.add('depth_km')
        elif c_lower in ['magnitude', 'mag', 'm']:
            if 'magnitude' not in mapped_targets:
                col_mapping[col] = 'magnitude'
                mapped_targets.add('magnitude')
        elif c_lower in ['eventid', 'event_id', 'id']:
            if 'event_id' not in mapped_targets:
                col_mapping[col] = 'event_id'
                mapped_targets.add('event_id')

    # 2. Substring fallback match check (only if target not mapped yet)
    for col in df.columns:
        if col in col_mapping:
            continue
        c_lower = col.lower()
        if 'time' in c_lower or 'date' in c_lower:
            if 'datetime' not in mapped_targets:
                col_mapping[col] = 'datetime'
                mapped_targets.add('datetime')
        elif 'lat' in c_lower:
            if 'latitude' not in mapped_targets:
                col_mapping[col] = 'latitude'
                mapped_targets.add('latitude')
        elif 'lon' in c_lower:
            if 'longitude' not in mapped_targets:
                col_mapping[col] = 'longitude'
                mapped_targets.add('longitude')
        elif 'dep' in c_lower:
            if 'depth_km' not in mapped_targets:
                col_mapping[col] = 'depth_km'
                mapped_targets.add('depth_km')
        elif 'mag' in c_lower:
            if 'magnitude' not in mapped_targets:
                col_mapping[col] = 'magnitude'
                mapped_targets.add('magnitude')
        elif 'id' in c_lower:
            if 'event_id' not in mapped_targets:
                col_mapping[col] = 'event_id'
                mapped_targets.add('event_id')

    df = df.rename(columns=col_mapping)

    # Ensure required columns exist
    required = ['datetime', 'latitude', 'longitude', 'depth_km', 'magnitude']
    for req in required:
        if req not in df.columns:
            raise KeyError(f"Required column '{req}' could not be identified in raw columns: {df.columns.tolist()}")

    # Generate event_id if missing
    if 'event_id' not in df.columns:
        df['event_id'] = [f"{region}_{i:08d}" for i in range(len(df))]

    # Drop null rows in critical geolocations
    df = df.dropna(subset=['latitude', 'longitude', 'magnitude', 'depth_km'])

    # Standardise datetimes (tz-naive)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce').dt.tz_localize(None)
    df = df.dropna(subset=['datetime'])

    # Filter magnitudes
    df = df[df['magnitude'] >= min_magnitude]
    
    # Filter by start date (instrumental completeness / InSAR era)
    if start_date is not None:
        df = df[df['datetime'] >= pd.to_datetime(start_date)]
    
    # Sort chronologically
    df = df.sort_values('datetime').reset_index(drop=True)

    # Compute inter-event times in seconds
    df['inter_event_time_sec'] = df['datetime'].diff().dt.total_seconds().fillna(0.0)

    # Assign segment IDs
    df['segment_id'] = df.apply(
        lambda row: get_segment_id(row['longitude'], row['latitude'], region),
        axis=1
    )

    df['region'] = region

    # Output standard schema
    final_cols = [
        'event_id', 'datetime', 'latitude', 'longitude', 'depth_km',
        'magnitude', 'inter_event_time_sec', 'segment_id', 'region'
    ]
    df = df[final_cols]

    output_path = output_dir / f"cleaned_catalog_{region}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaned and saved {len(df)} events to: {output_path}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Standardise raw seismic catalog data")
    parser.add_argument("--input_file", type=str, required=True, help="Path to raw file")
    parser.add_argument("--region", type=str, required=True, choices=["turkey", "japan", "indonesia", "philippines", "california", "chile", "global"])
    parser.add_argument("--output_dir", type=str, default="data/processed_catalogs")
    parser.add_argument("--mc", type=float, default=3.0, help="Magnitude completeness cutoff threshold")
    parser.add_argument("--start_date", type=str, default="2014-01-01", help="Clean only events from this date onwards")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_catalog(
        filepath=Path(args.input_file),
        region=args.region,
        output_dir=out_dir,
        min_magnitude=args.mc,
        start_date=args.start_date
    )


if __name__ == "__main__":
    main()