"""
plotting_part3.py
Paper-ready Part III figures.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import config_part3 as cfg
import ieee_style

ieee_style.set_ieee_style()


def _save(fig, name):
    os.makedirs(cfg.figures_dir, exist_ok=True)
    fig.savefig(os.path.join(cfg.figures_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
#  Experiment A — AWGN

def plot_accuracy_vs_snr(summary, methods=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    if methods is None:
        methods = summary["method"].unique()
    for m in methods:
        d = summary[summary["method"] == m].sort_values("snr_db")
        ax.errorbar(d["snr_db"], d["mean_accuracy"], yerr=d["se_accuracy"],
                    marker="o", capsize=4, label=m)
    ax.invert_xaxis()
    ax.axhline(0.5, ls="--", c="grey", label="Chance")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_title("AWGN Robustness — Accuracy vs SNR")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "accuracy_vs_snr")


def plot_accuracy_drop_vs_snr(summary, clean_acc, methods=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    if methods is None:
        methods = summary["method"].unique()
    for m in methods:
        d = summary[summary["method"] == m].sort_values("snr_db")
        base = clean_acc.get(m, d["mean_accuracy"].iloc[0])
        ax.plot(d["snr_db"], d["mean_accuracy"] - base, marker="o", label=m)
    ax.invert_xaxis()
    ax.axhline(0, ls="--", c="grey")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy Drop")
    ax.set_title("Accuracy Degradation Relative to Clean")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "accuracy_drop_vs_snr")


def plot_low_snr_bar(summary, snr=-10):
    d = summary[summary["snr_db"] == snr]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(d)), d["mean_accuracy"], yerr=d["se_accuracy"],
           capsize=4, color="steelblue", edgecolor="k")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["method"], rotation=45, ha="right", fontsize=8)
    ax.axhline(0.5, ls="--", c="grey", label="Chance")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy at SNR = {snr} dB")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "low_snr_accuracy_bar")
#  Experiment B — Compression

def plot_accuracy_vs_dim(hodge_s, graph_s, combined_s, node_acc):
    fig, ax = plt.subplots(figsize=(9, 5))
    for df, label in [(hodge_s, "Hodge phase"), (graph_s, "Graph spectral"),
                      (combined_s, "Node + Hodge phase")]:
        d = df.sort_values("feature_dim")
        ax.plot(d["feature_dim"], d["mean_accuracy"], marker="o", label=label)
        
        # Highlight k=4
        k4_data = d[d["k"] == 4]
        if not k4_data.empty:
            ax.scatter(k4_data["feature_dim"], k4_data["mean_accuracy"], s=100, facecolors='none', edgecolors='r', zorder=5)
            ax.annotate(f"k=4 ({int(k4_data['feature_dim'].iloc[0])} feat)", 
                        (k4_data["feature_dim"].iloc[0], k4_data["mean_accuracy"].iloc[0]),
                        textcoords="offset points", xytext=(10, -10), fontsize=8, color='r')
            
    ax.axhline(node_acc, ls="--", c="k", label=f"Node BP ({node_acc:.3f})")
    ax.axhline(0.5, ls="--", c="grey", alpha=0.5)
    ax.set_xlabel("Feature Dimension")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Feature Dimension (Highlighting Genuine Compression at k=4)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "accuracy_vs_feature_dimension")


def plot_accuracy_vs_k(hodge_s, graph_s, combined_s, node_acc):
    fig, ax = plt.subplots(figsize=(9, 5))
    for df, label in [(hodge_s, "Hodge phase"), (graph_s, "Graph spectral"),
                      (combined_s, "Node + Hodge phase")]:
        d = df.sort_values("k")
        ax.plot(d["k"], d["mean_accuracy"], marker="o", label=label)
    ax.axhline(node_acc, ls="--", c="k", label=f"Node BP ({node_acc:.3f})")
    ax.set_xlabel("k (retained spectral components)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs k")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "accuracy_vs_k")
#  Experiment C — Combined features

def plot_combined_bar(summary):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(summary)), summary["mean_accuracy"], yerr=summary["se_accuracy"],
           capsize=4, color="steelblue", edgecolor="k")
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(summary["method"], rotation=45, ha="right", fontsize=8)
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_ylabel("Accuracy")
    ax.set_title("Combined-Feature Complementarity")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "combined_feature_accuracy_bar")
#  Experiment D — Runtime

def plot_accuracy_vs_runtime(summary):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(summary["mean_total_ms"], summary["mean_accuracy"],
               s=summary["mean_feature_dim"] * 3, alpha=0.7, edgecolors="k")
    for _, r in summary.iterrows():
        ax.annotate(r["method"], (r["mean_total_ms"], r["mean_accuracy"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)
    ax.set_xlabel("Total time per trial (ms)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Runtime (bubble size = feature dim)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "accuracy_vs_runtime")
