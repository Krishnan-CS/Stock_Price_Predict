from scipy.stats import ks_2samp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Drift monitoring
# KS Test (Kolmogorov–Smirnov)
def ks_drift(ref, cur):
    """
    Compute KS drift for a numerical feature.
    Returns D-statistic and p-value.
    """
    ref = np.asarray(ref).astype(float)
    cur = np.asarray(cur).astype(float)

    stat, p = ks_2samp(ref, cur)
    return {"ks_stat": stat, "ks_pvalue": p}


# PSI (Population Stability Index)
def calculate_psi(ref, cur, bins=10):
    """
    PSI between reference and current distributions.
    """
    ref = np.asarray(ref).astype(float)
    cur = np.asarray(cur).astype(float)

    breakpoints = np.percentile(ref, np.linspace(0, 100, bins + 1))

    ref_counts, _ = np.histogram(ref, breakpoints)
    cur_counts, _ = np.histogram(cur, breakpoints)

    ref_perc = ref_counts / len(ref)
    cur_perc = cur_counts / len(cur)

    # Avoid divide-by-zero
    ref_perc = np.where(ref_perc == 0, 1e-6, ref_perc)
    cur_perc = np.where(cur_perc == 0, 1e-6, cur_perc)

    psi_val = np.sum((ref_perc - cur_perc) * np.log(ref_perc / cur_perc))
    return {"psi": psi_val}


# Compute feature drifts
def compute_feature_drifts(ref_df, cur_df):
    """
    Returns drift metrics (KS, PSI) for all features.
    """
    results = {}

    feature_list = ["open", "high", "low"]
    for f in feature_list:
        ref = ref_df[f].dropna()
        cur = cur_df[f].dropna()
        results[f] = {
            "ks": ks_drift(ref, cur),
            "psi": calculate_psi(ref, cur)
        }
    
    return results



def print_performance(da_metrics, reg_metrics):
    rows = []
    for horizon in reg_metrics.keys():
        rmse, mae, mape = reg_metrics[horizon]
        rows.append({
            "horizon": horizon,
            "directional_accuracy": da_metrics[horizon],
            "rmse": rmse,
            "mae": mae,
            "mape": mape
        })

    df = pd.DataFrame(rows)
    print(df)
    

# Retraining
def should_retrain(drift_report, da_metrics, reg_metrics, da_metrics_new, reg_metrics_new):
    """
    thresholds = {"psi": 0.2, "ks": 0.1, "rmse": 0.2}
    """
    # Drift checks
    thresholds = {"psi": 0.2, "ks": 0.1, "rmse": 0.2}
    for feat, r in drift_report.items():
        if r["psi"]["psi"] > thresholds["psi"]:
            return True
        
        if r["ks"]["ks_stat"] > thresholds["ks"]:
            return True

    # Performance check
    for horizon in reg_metrics.keys():
        performance_drop_rmse = reg_metrics_new[horizon] > reg_metrics[horizon] * 1.1
        if performance_drop_rmse:
            return True
    
    for horizon in da_metrics.keys():
        performance_drop_da = da_metrics_new[horizon] < da_metrics[horizon] * 0.9
        if performance_drop_da:
            return True

    return False


def monitoring_and_retraining_loop(
    ref_df, cur_df,
    da_metrics, reg_metrics,
    da_metrics_new, reg_metrics_new, last_train_time):
    drift = compute_feature_drifts(ref_df, cur_df)
    print_performance(da_metrics, reg_metrics)
    
    event_trigger = should_retrain(drift, da_metrics, reg_metrics, da_metrics_new, reg_metrics_new)
    time_trigger = last_train_time > 14  # If training has not been done in 14 days.

    if event_trigger or time_trigger:
        return True
    
    return False

