"""
edge_types.py — Edge Connection Kernels for Tectonic Graphs
==========================================================
Constructs the three physically-typed edge relationships for the Heterogeneous
Graph:
  1. Temporal edges (e_temporal) : connects consecutive events in time
     within the same segment.
  2. Coulomb stress-transfer edges (e_stress) : connects events in separate
     segments based on magnitude-dependent stress transfer radius r = 10^(0.5M).
  3. Cross-zone edges (e_cross_zone) : connects fault segments based on
     co-seismic correlation in training data.

"""

from enum import Enum
from typing import Tuple
import numpy as np
import pandas as pd
import torch
from torch import Tensor


class EdgeType(Enum):
    TEMPORAL = 1
    STRESS_TRANSFER = 2
    CROSS_ZONE = 3


def haversine_distance(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Computes great-circle distance between coordinate arrays in kilometers."""
    R = 6371.0  # Earth radius in km

    # Convert coordinates to radians
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    
    return R * c


def build_temporal_edges(
    events_df: pd.DataFrame,
    tau_days: float = 30.0
) -> Tuple[Tensor, Tensor]:
    """
    Connects consecutive events within the same fault segment.
    
    Edge weight = exp(-delta_t / tau).
    """
    src_indices = []
    dst_indices = []
    weights = []

    tau_sec = tau_days * 24.0 * 3600.0

    # Group by segment ID to isolate sequences
    grouped = events_df.groupby('segment_id')
    for _, group in grouped:
        if len(group) < 2:
            continue
        
        # Sorted indices
        idx = group.index.values
        times = pd.to_datetime(group['datetime']).values.astype(np.int64) // 10**9  # seconds

        # Connect event i -> event i+1
        src = idx[:-1]
        dst = idx[1:]
        
        dt = times[1:] - times[:-1]
        w = np.exp(-dt / tau_sec)

        src_indices.extend(src)
        dst_indices.extend(dst)
        weights.extend(w)

    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float).unsqueeze(-1)
    
    return edge_index, edge_weight


def build_stress_edges(
    events_df: pd.DataFrame,
) -> Tuple[Tensor, Tensor]:
    """
    Connects events on DIFFERENT segments within magnitude-dependent Coulomb stress radius:
        r <= 10^(0.5 * M_source) km
    
    Only connects forward in time (causal).
    """
    src_indices = []
    dst_indices = []
    edge_attrs = []

    lats = events_df['latitude'].values
    lons = events_df['longitude'].values
    mags = events_df['magnitude'].values
    times = pd.to_datetime(events_df['datetime']).values.astype(np.int64) // 10**9  # seconds
    segs = events_df['segment_id'].values

    num_events = len(events_df)

    # Perform distance query
    for i in range(num_events):
        r_coulomb = min(300.0, 10.0 ** (0.5 * mags[i]))  # stress interaction radius (clamped to 300km max)
        
        # Look ahead to future events within a 365-day temporal cutoff (viscoelastic stress relaxation)
        j_candidates = np.arange(i + 1, num_events)
        if len(j_candidates) == 0:
            continue
        
        # Limit to events occurring within 365 days to prevent quadratic computational complexity
        time_cutoff_sec = 365.0 * 24.0 * 3600.0
        dt_mask = (times[j_candidates] - times[i]) <= time_cutoff_sec
        j_candidates = j_candidates[dt_mask]

        # Filter out events on the same segment (handled by temporal edges)
        diff_seg_mask = segs[j_candidates] != segs[i]
        j_candidates = j_candidates[diff_seg_mask]
        
        if len(j_candidates) == 0:
            continue

        # Simple bounding box filter to speed up distance calculations (3 degrees lat/lon ~ 333 km upper bound)
        lat_diff = np.abs(lats[j_candidates] - lats[i])
        lon_diff = np.abs(lons[j_candidates] - lons[i])
        bbox_mask = (lat_diff <= 3.0) & (lon_diff <= 3.0)
        j_candidates = j_candidates[bbox_mask]
        
        if len(j_candidates) == 0:
            continue

        # Calculate distances
        distances = haversine_distance(
            lats[i], lons[i],
            lats[j_candidates], lons[j_candidates]
        )

        # Retain those within Coulomb radius
        valid = distances <= r_coulomb
        j_valid = j_candidates[valid]
        d_valid = distances[valid]

        if len(j_valid) > 0:
            dt_days = (times[j_valid] - times[i]) / (24.0 * 3600.0)
            src_indices.extend([i] * len(j_valid))
            dst_indices.extend(j_valid.tolist())
            
            chunk_attrs = np.stack([
                np.full(len(j_valid), mags[i]),
                d_valid,
                dt_days
            ], axis=1)
            edge_attrs.extend(chunk_attrs.tolist())

    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    return edge_index, edge_attr


def build_cross_zone_edges(
    events_df: pd.DataFrame,
    num_segments: int,
    correlation_threshold: float = 1.2
) -> Tuple[Tensor, Tensor]:
    """
    Connects segments based on correlation of event frequencies.
    
    Edge weight is the ratio of co-occurring event pairs to expected rate.
    """
    src_indices = []
    dst_indices = []
    weights = []

    # Count temporal co-occurrences in rolling 7-day windows
    df = events_df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime').sort_index()

    # Resample to weekly event counts per segment
    pivot = df.pivot_table(
        index=pd.Grouper(freq='7D'),
        columns='segment_id',
        values='event_id',
        aggfunc='count'
    ).fillna(0.0)

    # Compute correlation index matrix
    cols = pivot.columns.values
    n_cols = len(cols)
    
    corr_matrix = np.zeros((num_segments, num_segments))

    # Expectation rate per cell
    total_samples = len(pivot)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            seg_i = cols[i]
            seg_j = cols[j]

            p_i = (pivot[seg_i] > 0).sum() / total_samples
            p_j = (pivot[seg_j] > 0).sum() / total_samples
            
            # Observed joint occurrences
            joint = ((pivot[seg_i] > 0) & (pivot[seg_j] > 0)).sum() / total_samples
            
            # Ratio of observed to expected under independent assumption
            expected = p_i * p_j
            index = joint / (expected + 1e-9)

            if index > correlation_threshold:
                # Add bidirectional edges
                src_indices.extend([seg_i, seg_j])
                dst_indices.extend([seg_j, seg_i])
                weights.extend([index, index])

    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float).unsqueeze(-1)

    return edge_index, edge_weight