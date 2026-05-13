"""
main_part3.py
Orchestrate all Part III experiments, save results and generate figures.
"""

import os, logging
import numpy as np
import pandas as pd

import config_part3 as cfg
from experiments_part3 import (
    experiment_awgn,
    experiment_compression,
    experiment_combined,
    experiment_runtime,
    experiment_stats,
)
import plotting_part3 as plotting

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)


def _agg(df, groupby):
    return df.groupby(groupby).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x))),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_macro_f1=("macro_f1", "mean"),
    ).reset_index()


def main():
    os.makedirs(cfg.figures_dir, exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)
    #  A. AWGN Robustness
    awgn_df = experiment_awgn()
    awgn_df.to_csv(os.path.join(cfg.results_dir, "awgn_subject_results.csv"), index=False)

    import stats_utils
    #  B. Compression
    hodge_df, graph_df, combined_trunc_df = experiment_compression()

    hodge_summary = hodge_df.groupby(["k", "feature_dim"]).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x)))
    ).reset_index()
    
    graph_summary = graph_df.groupby(["k", "feature_dim"]).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x)))
    ).reset_index()
    
    hodge_summary.to_csv(os.path.join(cfg.results_dir, "hodge_truncation_summary.csv"), index=False)
    graph_summary.to_csv(os.path.join(cfg.results_dir, "graph_truncation_summary.csv"), index=False)

    # Compute stats for awgn at SNR=-10
    awgn_m10 = awgn_df[awgn_df['snr_db'] == -10]
    # We need subject-level means for paired tests
    awgn_subj = awgn_m10.groupby(['subject', 'method'])['accuracy'].mean().reset_index()
    awgn_stats = stats_utils.compute_and_format_table_stats(awgn_subj, baseline_method="Node BP + SVM")
    
    awgn_summary = awgn_df.groupby(["method", "snr_db"]).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x))),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_macro_f1=("macro_f1", "mean"),
    ).reset_index()
    awgn_summary.to_csv(os.path.join(cfg.results_dir, "awgn_summary.csv"), index=False)
    
    # Wide table for LaTeX
    awgn_wide = awgn_summary.pivot(index="method", columns="snr_db", values="mean_accuracy").reset_index()
    awgn_wide = awgn_wide.merge(awgn_stats, on="method", how="left")
    awgn_wide.rename(columns={'stats_str': 'Δ vs Node BP at -10dB [95% CI], p'}, inplace=True)
    
    awgn_wide.to_csv(os.path.join(cfg.results_dir, "awgn_wide.csv"), index=False)

    log.info(f"AWGN summary:\n{awgn_summary.to_string(index=False)}")

    # Compute clean accuracies from combined experiment (run next)
    # but we can also get them from awgn_df itself at the highest SNR
    # For now, produce the plots
    #  B. Compression
    hodge_df, graph_df, combined_trunc_df = experiment_compression()

    for name, df in [("hodge_truncation", hodge_df),
                     ("graph_truncation", graph_df),
                     ("combined_truncation", combined_trunc_df)]:
        df.to_csv(os.path.join(cfg.results_dir, f"{name}_results.csv"), index=False)
        s = df.groupby("k").agg(
            feature_dim=("feature_dim", "mean"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x))),
            mean_macro_f1=("macro_f1", "mean"),
        ).reset_index()
        s.to_csv(os.path.join(cfg.results_dir, f"{name}_summary.csv"), index=False)
    #  C. Combined features
    comb_df = experiment_combined()
    comb_df.to_csv(os.path.join(cfg.results_dir, "combined_feature_results.csv"), index=False)

    comb_stats = stats_utils.compute_and_format_table_stats(comb_df, baseline_method="Node BP + SVM")
    
    comb_summary = comb_df.groupby("method").agg(
        feature_dim=("feature_dim", "mean"),
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        se_accuracy=("accuracy", lambda x: x.std() / np.sqrt(len(x))),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_macro_f1=("macro_f1", "mean"),
    ).reset_index()
    
    comb_summary = comb_summary.merge(comb_stats, on="method", how="left")
    comb_summary.rename(columns={'stats_str': 'Δ vs Node BP [95% CI], p'}, inplace=True)
    
    comb_summary.to_csv(os.path.join(cfg.results_dir, "combined_feature_summary.csv"), index=False)
    #  D. Runtime
    runtime_df = experiment_runtime()
    runtime_df.to_csv(os.path.join(cfg.results_dir, "runtime_results.csv"), index=False)

    runtime_summary = runtime_df.rename(columns={
        "feature_dim": "mean_feature_dim",
        "total_ms": "mean_total_ms",
        "accuracy": "mean_accuracy",
    })
    runtime_summary.to_csv(os.path.join(cfg.results_dir, "runtime_summary.csv"), index=False)
    #  E. Statistical tests
    stats_df = experiment_stats(comb_df, awgn_df)
    stats_df.to_csv(os.path.join(cfg.results_dir, "statistical_tests.csv"), index=False)

    log.info(f"Statistical tests:\n{stats_df.to_string(index=False)}")
    #  Plots
    plot_methods = [
        "Node BP + SVM",
        "Graph spectral + SVM",
        "Gradient edge-flow + SVM",
        "Full Hodge phase (dWPLI) + SVM",
        "Compact Hodge k=8 (dWPLI) + SVM",
        "Node + Compact Hodge k=8 (dWPLI) + SVM",
    ]

    plotting.plot_accuracy_vs_snr(awgn_summary, plot_methods)

    # Clean accuracies from combined experiment
    clean_acc = dict(zip(comb_summary["method"], comb_summary["mean_accuracy"]))
    plotting.plot_accuracy_drop_vs_snr(awgn_summary, clean_acc, plot_methods)
    plotting.plot_low_snr_bar(awgn_summary, snr=-10)

    # Compression summaries
    h_s = hodge_df.groupby("k").agg(feature_dim=("feature_dim", "mean"),
                                     mean_accuracy=("accuracy", "mean")).reset_index()
    g_s = graph_df.groupby("k").agg(feature_dim=("feature_dim", "mean"),
                                     mean_accuracy=("accuracy", "mean")).reset_index()
    c_s = combined_trunc_df.groupby("k").agg(feature_dim=("feature_dim", "mean"),
                                              mean_accuracy=("accuracy", "mean")).reset_index()
    node_acc = float(comb_summary[comb_summary["method"] == "Node BP + SVM"]["mean_accuracy"].iloc[0])

    plotting.plot_accuracy_vs_dim(h_s, g_s, c_s, node_acc)
    plotting.plot_accuracy_vs_k(h_s, g_s, c_s, node_acc)
    plotting.plot_combined_bar(comb_summary)
    plotting.plot_accuracy_vs_runtime(runtime_summary)

    log.info("Part III Pipeline Complete.")


if __name__ == "__main__":
    main()
