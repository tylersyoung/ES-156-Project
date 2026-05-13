"""
stats_utils.py
Utilities for statistical reporting: bootstrap CIs, Wilcoxon signed-rank tests,
Cliff's delta effect size, and Holm-Bonferroni multi-test correction.
"""

import numpy as np
import pandas as pd
from scipy import stats

def cliffs_delta(x, y):
    """
    Compute Cliff's delta effect size.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    m, n = len(x), len(y)
    
    diffs = x[:, None] - y[None, :]
    pos = np.sum(diffs > 0)
    neg = np.sum(diffs < 0)
    
    return (pos - neg) / (m * n)

def compute_paired_stats(method_accs, baseline_accs, alpha=0.05, n_resamples=10000):
    """
    Returns: dict with mean_diff, ci_lower, ci_upper, p_value, cliffs_d
    """
    method_accs = np.asarray(method_accs)
    baseline_accs = np.asarray(baseline_accs)
    diffs = method_accs - baseline_accs
    
    mean_diff = np.mean(diffs)
    
    # CI
    if np.all(diffs == 0):
        ci_lower, ci_upper = 0.0, 0.0
    else:
        res = stats.bootstrap((diffs,), np.mean, confidence_level=1-alpha,
                              n_resamples=n_resamples, method='BCa', random_state=42)
        ci_lower, ci_upper = res.confidence_interval.low, res.confidence_interval.high
        
    # Wilcoxon signed-rank test
    _, p_val = stats.wilcoxon(diffs)
        
    # Cliff's delta
    c_delta = cliffs_delta(method_accs, baseline_accs)
    
    return {
        "mean_diff": mean_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_val,
        "cliffs_d": c_delta
    }

def holm_bonferroni(p_values, alpha=0.05):
    """
    Manual implementation of Holm-Bonferroni correction.
    Returns adjusted p-values and boolean array of rejections.
    """
    p_values = np.asarray(p_values)
    m = len(p_values)
    
    if m == 0:
        return np.array([]), np.array([], dtype=bool)
        
    sort_idx = np.argsort(p_values)
    unsort_idx = np.argsort(sort_idx)
    
    sorted_p = p_values[sort_idx]
    adj_p = np.zeros(m)
    
    running_max = 0.0
    for i in range(m):
        val = sorted_p[i] * (m - i)
        running_max = max(running_max, val)
        adj_p[i] = min(running_max, 1.0)
        
    adj_p_unsorted = adj_p[unsort_idx]
    reject = adj_p_unsorted < alpha
    
    return adj_p_unsorted, reject

def format_stats_column(df_stats):
    """
    Given a dataframe containing mean_diff, ci_lower, ci_upper, and adjusted_p,
    returns a list of formatted strings: "delta [CI_low, CI_high], p=..."
    """
    formatted = []
    for _, row in df_stats.iterrows():
        md = row['mean_diff']
        cl = row['ci_lower']
        cu = row['ci_upper']
        p = row['adjusted_p']
        
        # If the method is the baseline itself, just put "-"
        if np.isnan(md) or (md == 0 and cl == 0 and cu == 0 and p == 1.0):
            formatted.append("---")
            continue
            
        # Format the p-value
        if p < 0.001:
            p_str = "p<0.001*"
        elif p < 0.05:
            p_str = f"p={p:.3f}*"
        else:
            p_str = f"p={p:.3f}"
            
        s = f"{md:+.3f} [{cl:+.3f}, {cu:+.3f}], {p_str}"
        formatted.append(s)
        
    return formatted

def compute_and_format_table_stats(subject_df, baseline_method="Node BP + SVM"):
    """
    Compute statistics for a dataframe containing (subject, method, accuracy).
    Applies Holm-Bonferroni across all methods compared to baseline.
    Returns a dataframe mapping method to the formatted stats string.
    """
    if baseline_method not in subject_df['method'].values:
        # If baseline isn't in this dataframe (e.g. some runs), just return empty
        methods = subject_df['method'].unique()
        return pd.DataFrame({"method": methods, "stats_str": ["---"] * len(methods)})
        
    # Pivot to get subjects as rows, methods as columns
    pivot = subject_df.pivot(index='subject', columns='method', values='accuracy')
    baseline_accs = pivot[baseline_method].values
    
    results = []
    methods_to_test = [m for m in pivot.columns if m != baseline_method]
    
    p_values = []
    for m in methods_to_test:
        method_accs = pivot[m].values
        stats_dict = compute_paired_stats(method_accs, baseline_accs)
        p_values.append(stats_dict['p_value'])
        stats_dict['method'] = m
        results.append(stats_dict)
        
    if not results:
        return pd.DataFrame({"method": [baseline_method], "stats_str": ["---"]})
        
    res_df = pd.DataFrame(results)
    
    # Holm-Bonferroni correction
    adj_p, _ = holm_bonferroni(p_values)
    res_df['adjusted_p'] = adj_p
    
    # Format
    res_df['stats_str'] = format_stats_column(res_df)
    
    # Add baseline row
    baseline_row = pd.DataFrame({
        "method": [baseline_method],
        "stats_str": ["---"]
    })
    
    final_df = pd.concat([baseline_row, res_df[['method', 'stats_str']]], ignore_index=True)
    return final_df
