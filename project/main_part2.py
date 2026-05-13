"""
main_part2.py
Orchestrate the full Part II pipeline across all subjects.
"""

import os
import logging
import pandas as pd
import numpy as np

import config_part2 as cfg
from experiments_part2 import run_subject
import plotting_part2 as plotting

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')


def main():
    logging.info("Starting Part II Pipeline...")

    # Create output directories
    os.makedirs(cfg.figures_dir, exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)

    os.makedirs(cfg.processed_dir, exist_ok=True)

    subjects = list(range(1, 10))

    all_results = []
    all_complex_stats = []

    for subj in subjects:
        results, cstats = run_subject(subj)
        all_results.extend(results)
        all_complex_stats.append(cstats)

    # Per-subject results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(cfg.results_dir, 'part2_subject_results.csv'), index=False)

    import stats_utils
    stats_df = stats_utils.compute_and_format_table_stats(results_df, baseline_method="Node BP + SVM")

    # Method summary
    summary = results_df.groupby('method').agg(
        mean_accuracy=('accuracy', 'mean'),
        std_accuracy=('accuracy', 'std'),
        se_accuracy=('accuracy', lambda x: x.std() / np.sqrt(len(x))),
        mean_balanced_accuracy=('balanced_accuracy', 'mean'),
        mean_macro_f1=('macro_f1', 'mean'),
        mean_feature_dim=('feature_dim', 'mean'),
    ).reset_index()
    
    summary = summary.merge(stats_df, on='method', how='left')
    summary.rename(columns={'stats_str': 'Δ vs Node BP [95% CI], p'}, inplace=True)
    
    summary.to_csv(os.path.join(cfg.results_dir, 'part2_summary.csv'), index=False)
    

    logging.info(f"\n{summary.to_string(index=False)}")

    # Complex summary
    complex_df = pd.DataFrame(all_complex_stats)
    complex_df.to_csv(os.path.join(cfg.results_dir, 'complex_summary.csv'), index=False)


    # Truncation summary 
    trunc_rows = results_df[results_df['method'].str.startswith('Hodge spectral k=')]
    if not trunc_rows.empty:
        # Extract k from method name
        trunc_rows = trunc_rows.copy()
        trunc_rows['k'] = trunc_rows['method'].str.extract(r'k=(\d+)').astype(int)
        trunc_summary = trunc_rows.groupby('k').agg(
            feature_dim=('feature_dim', 'mean'),
            mean_accuracy=('accuracy', 'mean'),
            std_accuracy=('accuracy', 'std'),
            mean_macro_f1=('macro_f1', 'mean'),
        ).reset_index()
        trunc_summary.to_csv(os.path.join(cfg.results_dir, 'hodge_truncation_summary.csv'), index=False)


    # Energy validation summary 
    logging.info("\n=== Energy Validation (avg over subjects) ===")
    energy_cols = [
        'gradient_avg_exact', 'gradient_avg_coexact', 'gradient_avg_harmonic',
        'sinphase_avg_exact', 'sinphase_avg_coexact', 'sinphase_avg_harmonic',
        'dwpli_avg_exact', 'dwpli_avg_coexact', 'dwpli_avg_harmonic',
    ]
    for col in energy_cols:
        if col in complex_df.columns:
            logging.info(f"  {col}: {complex_df[col].mean():.4f}")

    #  Aggregate plots
    plotting.plot_accuracy_comparison(summary)
    plotting.plot_subjectwise_accuracy(results_df, methods_to_plot=[
        'Node BP + SVM', 'Gradient edge-flow + SVM',
        'Phase edge-flow (sin) + SVM', 'Phase edge-flow (dWPLI) + SVM',
        'Full Hodge spectral (dWPLI) + SVM',
        'Compact Hodge k=8 (dWPLI) + SVM'
    ])
    plotting.plot_complex_size(complex_df)

    logging.info("Part II Pipeline Complete.")


if __name__ == '__main__':
    main()
