"""
metrics.py — Evaluation Metrics Suite
======================================
Defines all validation metrics, bootstrapping for 95% confidence intervals,
Molchan scoring, and paired permutation tests for statistical significance.

"""

from typing import Dict, Tuple, List, Callable, Any, Optional

import numpy as np
import scipy.stats as stats
import sklearn.metrics as sklearn_metrics
import torch
from torch import Tensor


def compute_all_metrics(
    lambda_pred: Tensor,
    n_observed: Tensor,
    phi: Optional[Tensor] = None,
    delta_t: float = 30.0,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Computes binarised and probabilistic forecast metrics.
    
    Exceedance probability: p = 1 - exp(-lambda * delta_t)
    Threshold is applied to p to evaluate binary prediction tasks.
    """
    # Align and convert to numpy
    lam = lambda_pred.detach().cpu().squeeze().numpy()
    n = n_observed.detach().cpu().squeeze().numpy()
    
    # Force 1D arrays
    if lam.ndim == 0:
        lam = np.array([lam])
    if n.ndim == 0:
        n = np.array([n])

    p = 1.0 - np.exp(-lam * delta_t)
    
    y_pred = (p >= threshold).astype(float)
    y_true = (n >= 1.0).astype(float)

    # NLL computation
    expected_counts = lam * delta_t
    log_term = n * np.log(expected_counts + 1e-9)
    nll = np.mean(expected_counts - log_term)

    # Default metrics structure
    res = {
        'precision': 0.0,
        'recall': 0.0,
        'f1': 0.0,
        'fdr': 0.0,
        'accuracy': 0.0,
        'roc_auc': 0.5,
        'pr_auc': 0.5,
        'nll': float(nll),
    }

    # Binarised checks
    if y_true.sum() > 0 and (1.0 - y_true).sum() > 0:
        res['precision'] = float(sklearn_metrics.precision_score(y_true, y_pred, zero_division=0))
        res['recall'] = float(sklearn_metrics.recall_score(y_true, y_pred, zero_division=0))
        res['f1'] = float(sklearn_metrics.f1_score(y_true, y_pred, zero_division=0))
        res['fdr'] = 1.0 - res['precision']
        res['accuracy'] = float(sklearn_metrics.accuracy_score(y_true, y_pred))
        res['roc_auc'] = float(sklearn_metrics.roc_auc_score(y_true, p))
        
        precision_curve, recall_curve, _ = sklearn_metrics.precision_recall_curve(y_true, p)
        res['pr_auc'] = float(sklearn_metrics.auc(recall_curve, precision_curve))

    if phi is not None:
        phi_vals = phi.detach().cpu().squeeze().numpy()
        if phi_vals.ndim == 0:
            phi_vals = np.array([phi_vals])
        
        if len(phi_vals) > 1 and phi_vals.var() > 0:
            r_val, _ = stats.pearsonr(phi_vals, lam)
            res['pearson_r'] = float(r_val)
        else:
            res['pearson_r'] = 0.0

    return res


def bootstrap_confidence_intervals(
    lambda_pred: Tensor,
    n_observed: Tensor,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    delta_t: float = 30.0,
    threshold: float = 0.5
) -> Dict[str, Tuple[float, float, float]]:
    """
    Computes 95% bootstrap confidence intervals for all metrics.
    """
    lam = lambda_pred.detach().cpu().squeeze().numpy()
    n = n_observed.detach().cpu().squeeze().numpy()
    
    num_samples = len(lam)
    
    bootstrap_results: Dict[str, List[float]] = {}

    for _ in range(n_bootstrap):
        # Resample index indices with replacement
        indices = np.random.choice(num_samples, size=num_samples, replace=True)
        lam_b = torch.tensor(lam[indices])
        n_b = torch.tensor(n[indices])
        
        metrics = compute_all_metrics(lam_b, n_b, delta_t=delta_t, threshold=threshold)
        
        for k, v in metrics.items():
            if k not in bootstrap_results:
                bootstrap_results[k] = []
            bootstrap_results[k].append(v)

    # Compute percentiles
    lower_pct = (1.0 - ci) / 2.0 * 100
    upper_pct = (1.0 + ci) / 2.0 * 100
    
    final_cis = {}
    for k, v_list in bootstrap_results.items():
        v_arr = np.array(v_list)
        mean_val = float(np.mean(v_arr))
        lower_val = float(np.percentile(v_arr, lower_pct))
        upper_val = float(np.percentile(v_arr, upper_pct))
        final_cis[k] = (mean_val, lower_val, upper_val)

    return final_cis


def molchan_score(
    lambda_pred: Tensor,
    n_observed: Tensor,
    n_alarm_levels: int = 20,
    delta_t: float = 30.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates coordinates for a Molchan error diagram.
    Alarm rate (fraction of segments alarmed) vs. Miss rate (fraction of M>=5 events missed).
    """
    lam = lambda_pred.detach().cpu().squeeze().numpy()
    n = n_observed.detach().cpu().squeeze().numpy()
    
    y_true = (n >= 1.0).astype(float)
    total_events = y_true.sum()
    
    if total_events == 0:
        return np.linspace(0, 1, n_alarm_levels), np.linspace(1, 0, n_alarm_levels)

    # Exceedance probabilities
    p = 1.0 - np.exp(-lam * delta_t)

    alarm_rates = []
    miss_rates = []

    # Sweep thresholds from 0 to 1
    thresholds = np.linspace(1.0, 0.0, n_alarm_levels)
    for thresh in thresholds:
        alarms = (p >= thresh).astype(float)
        
        alarm_rate = alarms.mean()
        misses = y_true * (1.0 - alarms)
        miss_rate = misses.sum() / total_events

        alarm_rates.append(alarm_rate)
        miss_rates.append(miss_rate)

    return np.array(alarm_rates), np.array(miss_rates)


def paired_permutation_test(
    pred_A: Tensor,
    pred_B: Tensor,
    n_observed: Tensor,
    metric_name: str = 'f1',
    n_permutations: int = 10000,
    delta_t: float = 30.0,
    threshold: float = 0.5
) -> float:
    """
    Paired permutation test to determine statistical significance.
    """
    lam_A = pred_A.detach().cpu().squeeze().numpy()
    lam_B = pred_B.detach().cpu().squeeze().numpy()
    n = n_observed.detach().cpu().squeeze().numpy()
    
    num_samples = len(lam_A)

    # Base difference
    metrics_A = compute_all_metrics(pred_A, n_observed, delta_t=delta_t, threshold=threshold)
    metrics_B = compute_all_metrics(pred_B, n_observed, delta_t=delta_t, threshold=threshold)
    base_diff = abs(metrics_A[metric_name] - metrics_B[metric_name])

    count_greater = 0
    for _ in range(n_permutations):
        # Swap predictions randomly with probability 0.5
        swap = np.random.choice([False, True], size=num_samples)
        
        lam_perm_A = np.where(swap, lam_B, lam_A)
        lam_perm_B = np.where(swap, lam_A, lam_B)

        m_perm_A = compute_all_metrics(torch.tensor(lam_perm_A), torch.tensor(n), delta_t=delta_t, threshold=threshold)
        m_perm_B = compute_all_metrics(torch.tensor(lam_perm_B), torch.tensor(n), delta_t=delta_t, threshold=threshold)
        
        perm_diff = abs(m_perm_A[metric_name] - m_perm_B[metric_name])
        if perm_diff >= base_diff:
            count_greater += 1

    return float(count_greater / n_permutations)


if __name__ == "__main__":
    # Quick sanity checks
    torch.manual_seed(42)
    lam_A = torch.rand(50) * 0.1
    lam_B = torch.rand(50) * 0.08
    n_obs = torch.randint(0, 2, (50,)).float()

    res = compute_all_metrics(lam_A, n_obs)
    print("Baseline Metrics:", res)
    assert 'f1' in res

    cis = bootstrap_confidence_intervals(lam_A, n_obs, n_bootstrap=100)
    print("Bootstrap F1 Interval:", cis['f1'])

    p_val = paired_permutation_test(lam_A, lam_B, n_obs, n_permutations=500)
    print(f"Permutation p-value: {p_val:.4f}")
    
    alarm_r, miss_r = molchan_score(lam_A, n_obs)
    print(f"Molchan curves size: {len(alarm_r)}")
    assert len(alarm_r) == len(miss_r)
    print("metrics.py sanity check PASSED")