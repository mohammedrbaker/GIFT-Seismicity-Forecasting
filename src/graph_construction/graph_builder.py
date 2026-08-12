"""
graph_builder.py — Heterogeneous Tectonic Graph Builder
======================================================
Fuses the rolling catalog features and InSAR coupling features into PyTorch
Geometric HeteroData objects. Implements a temporal sliding window graph dataset
class.

"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData, InMemoryDataset

from edge_types import (
    build_temporal_edges,
    build_stress_edges,
    build_cross_zone_edges
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Global cache for static segment correlation network edges
_cross_zone_cache = {}


def build_gift_graph(
    catalog_df: pd.DataFrame,
    features_df: pd.DataFrame,
    coupling_df: pd.DataFrame,
    end_date: pd.Timestamp,
    forecast_window_days: int = 30,
) -> HeteroData:
    """
    Constructs a single HeteroData object representing the tectonic graph state
    up to `end_date`.

    Parameters
    ----------
    catalog_df : pd.DataFrame
        Cleaned earthquake catalog DataFrame containing all events.
    features_df : pd.DataFrame
        Rolling feature DataFrame containing node features per segment.
    coupling_df : pd.DataFrame
        InSAR coupling data.
        Columns: [segment_id, date, phi, delta_v]
    end_date : pd.Timestamp
        The current time step boundary. Events after this are not visible
        (prevents look-ahead), except to compute targets.
    forecast_window_days : int
        Size of future target observation window.

    Returns
    -------
    HeteroData
        PyTorch Geometric HeteroData graph object.
    """
    # 1. Filter historical events up to end_date, limiting to the last 365 days (viscoelastic memory window)
    history_events = catalog_df[
        (catalog_df['datetime'] <= end_date) & 
        (catalog_df['datetime'] > end_date - pd.Timedelta(days=365))
    ].copy()
    history_events = history_events.sort_values('datetime').reset_index(drop=True)
    num_events = len(history_events)

    # 2. Extract segment features at end_date
    seg_features = features_df[features_df['window_end_date'] == end_date].copy()
    seg_features = seg_features.sort_values('segment_id').reset_index(drop=True)
    num_segments = len(seg_features)

    # Aligned InSAR coupling values at end_date
    seg_coupling = coupling_df[coupling_df['date'] == end_date].copy()
    seg_coupling = seg_coupling.sort_values('segment_id').reset_index(drop=True)
    
    # Merge features and coupling
    merged_seg = pd.merge(seg_features, seg_coupling, on='segment_id', how='left').fillna(0.0)

    # Compile segment node features: [phi, delta_v, event_rate_30d, mean_magnitude_30d, b_value_30d]
    seg_x = merged_seg[[
        'phi', 'delta_v', 'event_rate_30d', 'mean_magnitude_30d', 'b_value_30d'
    ]].values
    
    # Compile event node features: [magnitude, depth_km, log_inter_event_time, segment_id_one_hot]
    # We include log of inter-event time to avoid scale skew
    log_iet = np.log10(history_events['inter_event_time_sec'].values + 1.0)
    event_x = np.stack([
        history_events['magnitude'].values,
        history_events['depth_km'].values,
        log_iet,
    ], axis=1)

    # 3. Create PyG Graph Data
    data = HeteroData()
    data['event'].x = torch.tensor(event_x, dtype=torch.float)
    data['segment'].x = torch.tensor(seg_x, dtype=torch.float)
    data['event'].num_nodes = num_events
    data['segment'].num_nodes = num_segments

    # Store event timestamps in days (offset from first event in window)
    if num_events > 0:
        event_times = pd.to_datetime(history_events['datetime'])
        start_time = event_times.min()
        td = (event_times - start_time).dt.total_seconds() / (24.0 * 3600.0)
        data['event'].time_deltas = torch.tensor(td.values, dtype=torch.float)

    # 4. Construct edges using connection kernels
    if num_events > 1:
        # e_temporal
        t_edge_index, t_edge_weight = build_temporal_edges(history_events)
        data['event', 'temporal', 'event'].edge_index = t_edge_index
        data['event', 'temporal', 'event'].edge_attr = t_edge_weight

        # e_stress
        s_edge_index, s_edge_attr = build_stress_edges(history_events)
        data['event', 'stress', 'event'].edge_index = s_edge_index
        data['event', 'stress', 'event'].edge_attr = s_edge_attr

    # Map absolute segment IDs to contiguous graph node indices [0, num_segments - 1]
    seg_id_map = {sid: idx for idx, sid in enumerate(sorted(merged_seg['segment_id'].unique()))}

    # e_cross_zone (cached segment co-seismic network)
    cache_key = (num_segments, id(catalog_df))
    if cache_key in _cross_zone_cache:
        c_edge_index, c_edge_weight = _cross_zone_cache[cache_key]
    else:
        c_edge_index, c_edge_weight = build_cross_zone_edges(catalog_df, num_segments)
        _cross_zone_cache[cache_key] = (c_edge_index, c_edge_weight)
        
    # Map cross-zone absolute segment IDs to contiguous indices
    cz_src = c_edge_index[0].numpy()
    cz_dst = c_edge_index[1].numpy()
    cz_w = c_edge_weight.squeeze(-1).numpy() if c_edge_weight.dim() > 1 else c_edge_weight.numpy()
    
    mapped_src = []
    mapped_dst = []
    mapped_w = []
    for s, d, w in zip(cz_src, cz_dst, cz_w):
        if s in seg_id_map and d in seg_id_map:
            mapped_src.append(seg_id_map[s])
            mapped_dst.append(seg_id_map[d])
            mapped_w.append(w)
            
    data['segment', 'cross_zone', 'segment'].edge_index = torch.tensor([mapped_src, mapped_dst], dtype=torch.long)
    data['segment', 'cross_zone', 'segment'].edge_attr = torch.tensor(mapped_w, dtype=torch.float).unsqueeze(-1)

    # belongs_to / contains (bipartite event-segment links)
    if num_events > 0:
        event_segs_mapped = [seg_id_map.get(sid, 0) for sid in history_events['segment_id'].values]
        belongs_to_idx = torch.stack([
            torch.arange(num_events),
            torch.tensor(event_segs_mapped, dtype=torch.long)
        ])
        data['event', 'belongs_to', 'segment'].edge_index = belongs_to_idx

        contains_idx = torch.stack([
            torch.tensor(event_segs_mapped, dtype=torch.long),
            torch.arange(num_events)
        ])
        data['segment', 'contains', 'event'].edge_index = contains_idx

    # 5. Compute ground-truth future target window labels
    # Target window is [end_date, end_date + forecast_window_days]
    target_start = end_date
    target_end = end_date + pd.Timedelta(days=forecast_window_days)
    
    future_events = catalog_df[
        (catalog_df['datetime'] > target_start) & 
        (catalog_df['datetime'] <= target_end)
    ]

    # Count future events per segment
    future_counts = future_events.groupby('segment_id').size().to_dict()
    
    # Exceedance labels (M >= 5.0 in future window)
    sig_future_events = future_events[future_events['magnitude'] >= 5.0]
    sig_future_counts = sig_future_events.groupby('segment_id').size().to_dict()

    y_rate = []
    y_binary = []

    for seg_id in sorted(merged_seg['segment_id'].unique()):
        # Seismicity rate = events/day
        cnt = future_counts.get(seg_id, 0)
        y_rate.append(cnt / forecast_window_days)
        
        # Binary target: 1 if at least one M>=5.0 event, else 0
        sig_cnt = sig_future_counts.get(seg_id, 0)
        y_binary.append(1.0 if sig_cnt > 0 else 0.0)

    data['segment'].y = torch.tensor(y_binary, dtype=torch.float).unsqueeze(-1)
    data['segment'].y_rate = torch.tensor(y_rate, dtype=torch.float).unsqueeze(-1)

    return data


class GraphDataset(InMemoryDataset):
    """
    In-memory dataset of heterogeneous tectonic graphs.
    """

    def __init__(
        self,
        root: str,
        catalog_path: Path,
        features_path: Path,
        coupling_path: Path,
        slide_step_days: int = 7,
        forecast_window_days: int = 30,
        transform: Any = None,
        pre_transform: Any = None,
    ):
        self.catalog_path = Path(catalog_path)
        self.features_path = Path(features_path)
        self.coupling_path = Path(coupling_path)
        self.slide_step_days = slide_step_days
        self.forecast_window_days = forecast_window_days

        # Ensure parent processed directory exists to avoid torch.save directory missing error
        processed_dir = Path(root) / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self) -> List[str]:
        return [self.catalog_path.name, self.features_path.name, self.coupling_path.name]

    @property
    def processed_file_names(self) -> List[str]:
        return ['dataset.pt']

    def download(self):
        pass

    def process(self):
        # Read files
        catalog_df = pd.read_csv(self.catalog_path)
        catalog_df['datetime'] = pd.to_datetime(catalog_df['datetime'])

        features_df = pd.read_csv(self.features_path)
        features_df['window_end_date'] = pd.to_datetime(features_df['window_end_date'])

        coupling_df = pd.read_csv(self.coupling_path)
        coupling_df['date'] = pd.to_datetime(coupling_df['date'])

        # Get chronological sequence of sliding windows
        dates = sorted(features_df['window_end_date'].unique())

        data_list = []
        for i, dt in enumerate(dates):
            # Reserve final forecast window at the end to prevent out of bounds targets
            if dt + pd.Timedelta(days=self.forecast_window_days) > catalog_df['datetime'].max():
                break
            
            logger.info(f"Processing graph index {i:03d} for date: {dt.date()}")
            graph = build_gift_graph(
                catalog_df=catalog_df,
                features_df=features_df,
                coupling_df=coupling_df,
                end_date=dt,
                forecast_window_days=self.forecast_window_days
            )
            data_list.append(graph)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        logger.info(f"Saved processed graph dataset with {len(data_list)} items to: {self.processed_paths[0]}")