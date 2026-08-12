"""
coupling_extractor.py — InSAR Coupling Wrapper
=============================================
Loads the pre-calculated or proxy coupling CSV and extracts a tensor of
[phi, delta_v] for each segment node, matching the HGT graph initialization.

"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import Tensor


class CouplingExtractorWrapper:
    """
    Thin wrapper to load, align, and extract coupling features per segment.
    """

    def __init__(self, coupling_csv_path: Path):
        self.path = Path(coupling_csv_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Coupling database file not found: {self.path}")
        self.df = pd.read_csv(self.path)
        self.df['date'] = pd.to_datetime(self.df['date'])

    def get_coupling_tensor(self, segment_ids: np.ndarray, date: pd.Timestamp) -> Tensor:
        """
        Extracts [phi, delta_v] features aligned with ordered segment IDs.
        """
        # Slice at specified date
        dt = pd.to_datetime(date)
        subset = self.df[self.df['date'] == dt].copy()
        
        # Build mapping dictionaries
        phi_map = subset.set_index('segment_id')['phi'].to_dict()
        dv_map = subset.set_index('segment_id')['delta_v'].to_dict()

        features = []
        for seg_id in segment_ids:
            phi = phi_map.get(int(seg_id), 0.5)  # default to moderate coupling if missing
            dv = dv_map.get(int(seg_id), 0.0)
            features.append([phi, dv])

        return torch.tensor(features, dtype=torch.float)


if __name__ == "__main__":
    # Create temporary mock coupling CSV for test
    temp_csv = Path("data/insar_processed/mock_coupling.csv")
    temp_csv.parent.mkdir(parents=True, exist_ok=True)
    
    mock_df = pd.DataFrame({
        'segment_id': [0, 1, 0, 1],
        'date': pd.to_datetime(['2026-01-01', '2026-01-01', '2026-01-08', '2026-01-08']),
        'phi': [0.8, 0.2, 0.85, 0.22],
        'delta_v': [0.1, -0.05, 0.12, -0.04],
        'source': ['Mock'] * 4
    })
    mock_df.to_csv(temp_csv, index=False)

    wrapper = CouplingExtractorWrapper(temp_csv)
    ids = np.array([0, 1])
    tensor = wrapper.get_coupling_tensor(ids, pd.Timestamp('2026-01-08'))
    print("Extracted tensor shape:", tensor.shape)
    assert tensor.shape == (2, 2)
    print("CouplingExtractorWrapper sanity check PASSED")

    # Clean up mock file
    if temp_csv.exists():
        temp_csv.unlink()