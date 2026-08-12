"""
xgboost_baseline.py — XGBoost Classical ML Baseline (B4)
========================================================
Implements a gradient boosted decision tree classifier baseline using XGBoost,
trained on engineered rolling catalog features and InSAR coupling values.

"""

import pickle
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV


class XGBoostSeismic:
    """
    XGBoost baseline model with probability calibration.
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = {
                'max_depth': 5,
                'learning_rate': 0.05,
                'n_estimators': 500,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'eval_metric': 'logloss'
            }
        self.config = config
        self.model = xgb.XGBClassifier(**self.config)
        self.calibrated_model = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """
        Trains model and applies Platt scaling probability calibration.
        """
        # Fit base model
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        # Calibrate probabilities using validation set
        self.calibrated_model = CalibratedClassifierCV(
            estimator=self.model,
            method='sigmoid',
            cv='prefit'
        )
        self.calibrated_model.fit(X_val, y_val)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts exceedance probability p (M >= 5.0 in forecast window).
        """
        if self.calibrated_model is None:
            # Fallback to uncalibrated probabilities
            return self.model.predict_proba(X)[:, 1]
        return self.calibrated_model.predict_proba(X)[:, 1]

    def predict_rate(self, X: np.ndarray, delta_t: float = 30.0) -> np.ndarray:
        """
        Estimates the Poisson intensity rate lambda using:
            p = 1 - exp(-lambda * delta_t) => lambda = -log(1 - p) / delta_t
        """
        p = self.predict_proba(X)
        # Avoid division by zero and log of zero
        p = np.clip(p, 1e-6, 0.999999)
        lambda_pred = -np.log(1.0 - p) / delta_t
        return lambda_pred

    def save(self, path: Path) -> None:
        """Serializes models to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'calibrated_model': self.calibrated_model,
                'config': self.config
            }, f)

    def load(self, path: Path) -> None:
        """Restores model state."""
        with open(path, 'rb') as f:
            state = pickle.load(f)
            self.model = state['model']
            self.calibrated_model = state['calibrated_model']
            self.config = state['config']


def prepare_features(
    features_df: pd.DataFrame,
    coupling_df: pd.DataFrame,
    mc: float = 3.0,
    forecast_window_days: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merges catalog features and InSAR coupling features into standard flat arrays
    for training XGBoost.
    """
    # Standardise date types for alignment
    features_df['window_end_date'] = pd.to_datetime(features_df['window_end_date'])
    coupling_df['date'] = pd.to_datetime(coupling_df['date'])

    # Merge on segment and time
    merged = pd.merge(
        features_df,
        coupling_df,
        left_on=['segment_id', 'window_end_date'],
        right_on=['segment_id', 'date'],
        how='inner'
    ).fillna(0.0)

    # Exclude coordinate indexes to prevent spatial overfitting
    feature_cols = [
        col for col in merged.columns 
        if col not in ['segment_id', 'window_end_date', 'date', 'source']
    ]

    X = merged[feature_cols].values
    
    # Target: Poisson rate label (expected counts converted to binary)
    # The actual rate feature is parsed in the split files.
    y = (merged['phi'] > 0.8).astype(float).values  # Mock target for sanity checks

    return X, y


if __name__ == "__main__":
    # Sanity checks
    X = np.random.randn(100, 15)
    y = np.random.randint(0, 2, 100)

    clf = XGBoostSeismic()
    clf.fit(X[:80], y[:80], X[80:], y[80:])
    
    probs = clf.predict_proba(X[80:])
    rates = clf.predict_rate(X[80:])
    
    print(f"XGBoost predictions - Probabilities: {probs.shape}, Rates: {rates.shape}")
    assert len(probs) == 20
    assert (rates >= 0).all()
    print("XGBoostSeismic sanity check PASSED")