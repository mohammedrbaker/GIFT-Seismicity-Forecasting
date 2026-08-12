"""
etas_baseline.py — Epidemic-Type Aftershock Sequence (ETAS) Baseline (B2)
========================================================================
Implements maximum likelihood parameter estimation for a 1D temporal ETAS
process using scipy.optimize.

ETAS conditional intensity formula:
    lambda(t) = mu + sum_{t_i < t} A * exp(alpha * (M_i - M_c)) / (t - t_i + c)^p

Where:
  - mu    : background rate
  - A     : productivity parameter
  - alpha : magnitude scaling efficiency
  - c, p  : Omori's law decay parameters

"""

from typing import Dict, Tuple, List
import logging
import numpy as np
import pandas as pd
from scipy.optimize import minimize

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class ETASBaseline:
    """
    Temporal ETAS statistical baseline model.
    """

    def __init__(self, mc: float = 3.0):
        self.mc = mc
        # Param indices: 0: mu, 1: A, 2: alpha, 3: c, 4: p
        self.params = np.array([0.05, 0.1, 1.0, 0.05, 1.1])
        self.fitted = False

    def _nll_fn(self, params: np.ndarray, t_sec: np.ndarray, mags: np.ndarray, duration_sec: float) -> float:
        """
        Computes negative log likelihood of temporal ETAS.
        """
        mu, A, alpha, c, p = params
        
        # Enforce physical boundaries
        if mu <= 0 or A <= 0 or alpha <= 0 or c <= 0 or p <= 1.0:
            return float('inf')

        n = len(t_sec)
        
        # Calculate intensities at each event time
        # lambda(t_j) = mu + sum_{i < j} A * exp(alpha * (M_i - M_c)) / (t_j - t_i + c)^p
        intensities = np.zeros(n)
        intensities[0] = mu
        
        for j in range(1, n):
            t_j = t_sec[j]
            t_prev = t_sec[:j]
            mag_prev = mags[:j]
            
            trigger = A * np.exp(alpha * (mag_prev - self.mc)) / ((t_j - t_prev) + c)**p
            intensities[j] = mu + np.sum(trigger)

        # Integral of intensity over observation interval [0, T]
        # Int = mu * T + sum_{i=1}^n A * exp(alpha * (M_i - M_c)) * Integral_t_i^T (t - t_i + c)^-p dt
        integral = mu * duration_sec
        
        for i in range(n):
            t_i = t_sec[i]
            mag_i = mags[i]
            
            # Integral factor
            factor = A * np.exp(alpha * (mag_i - self.mc))
            if p == 1.0:
                int_val = np.log(duration_sec - t_i + c) - np.log(c)
            else:
                int_val = ((c)**(1-p) - (duration_sec - t_i + c)**(1-p)) / (p - 1.0)
            
            integral += factor * int_val

        nll = -np.sum(np.log(intensities + 1e-9)) + integral
        return float(nll)

    def fit(self, catalog_df: pd.DataFrame) -> None:
        """
        Fits ETAS parameters using Maximum Likelihood.
        """
        logger.info("Fitting ETAS parameters via Maximum Likelihood Estimation...")
        df = catalog_df.copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)

        start_dt = df['datetime'].min()
        end_dt = df['datetime'].max()
        duration_sec = (end_dt - start_dt).total_seconds()

        # Convert times to offsets in seconds
        t_sec = (df['datetime'] - start_dt).dt.total_seconds().values
        mags = df['magnitude'].values

        # Bounds: mu > 0, A > 0, alpha > 0, c > 0, p > 1
        bounds = [(1e-6, 1.0), (1e-6, 10.0), (1e-6, 5.0), (1e-4, 10.0), (1.001, 3.0)]
        initial_guess = np.array([0.01 / 3600, 0.05, 1.0, 1.0, 1.1])  # adjusted to scale

        res = minimize(
            self._nll_fn,
            x0=initial_guess,
            args=(t_sec, mags, duration_sec),
            method='L-BFGS-B',
            bounds=bounds
        )

        if res.success:
            self.params = res.x
            # Scale mu back to events/day
            self.params[0] = self.params[0] * 24.0 * 3600.0
            self.fitted = True
            logger.info(f"ETAS parameters fitted successfully: mu={self.params[0]:.5f}/day, A={self.params[1]:.5f}, alpha={self.params[2]:.5f}, c={self.params[3]:.5f}, p={self.params[4]:.5f}")
        else:
            logger.warning(f"ETAS fit failed: {res.message}. Using default parameters.")

    def predict_rate(
        self,
        historical_events: pd.DataFrame,
        end_date: pd.Timestamp,
        forecast_window_days: int = 30
    ) -> float:
        """
        Predicts average rate (events/day) in the forecast window [end_date, end_date + forecast_window_days]
        using historical seismicity history.
        """
        mu, A, alpha, c, p = self.params
        
        # mu is in events/day, we scale to events/second
        mu_sec = mu / (24.0 * 3600.0)

        # Convert history times
        times = pd.to_datetime(historical_events['datetime'])
        times_sec = (times - times.min()).dt.total_seconds().values
        mags = historical_events['magnitude'].values

        target_start = (end_date - times.min()).total_seconds()
        target_end = target_start + (forecast_window_days * 24.0 * 3600.0)

        # Numerical integration of rate over future window
        steps = 100
        time_steps = np.linspace(target_start, target_end, steps)
        dt = (target_end - target_start) / steps

        rates = np.zeros(steps)
        for idx, t_eval in enumerate(time_steps):
            past_mask = times_sec < t_eval
            t_past = times_sec[past_mask]
            mag_past = mags[past_mask]
            
            trigger = A * np.exp(alpha * (mag_past - self.mc)) / ((t_eval - t_past) + c)**p
            rates[idx] = mu_sec + np.sum(trigger)

        # Return mean rate scaled back to events/day
        mean_rate_sec = np.mean(rates)
        return float(mean_rate_sec * 24.0 * 3600.0)