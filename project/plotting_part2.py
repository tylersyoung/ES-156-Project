"""
plotting_part2.py
Paper-ready figures for Part II: adjacency, graph layout, Hodge spectrum,
accuracy comparisons, subspace energies, energy comparison across flow types.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import config_part2 as cfg
import ieee_style

ieee_style.set_ieee_style()


def _save(fig, name):
    """Save figure to both PNG and PDF."""
    os.makedirs(cfg.figures_dir, exist_ok=True)
    fig.savefig(os.path.join(cfg.figures_dir, f"{name}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_adjacency(A_sparse, channel_names, subject_id):
    """Binary adjacency matrix as heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(A_sparse, cmap='Greys', interpolation='nearest')
    ax.set_xticks(range(len(channel_names)))
    ax.set_xticklabels(channel_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(channel_names)))
    ax.set_yticklabels(channel_names, fontsize=7)
    ax.set_title(f"Sparse Adjacency — Subject {subject_id}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    _save(fig, f"adjacency_subject_{subject_id}")


def plot_sparse_graph(pos_3d, edges, channel_names, subject_id):
    """2-D projection of the sparse graph on the scalp."""
    if pos_3d is None:
        return
    # Use x, y for scalp plot
    x = pos_3d[:, 0]
    y = pos_3d[:, 1]

    fig, ax = plt.subplots(figsize=(7, 7))
    # Draw edges
    for (i, j) in edges:
        ax.plot([x[i], x[j]], [y[i], y[j]], 'k-', lw=0.8, alpha=0.5)
    # Draw nodes
    ax.scatter(x, y, s=120, c='steelblue', edgecolors='k', zorder=5)
    for idx, name in enumerate(channel_names):
        ax.annotate(name, (x[idx], y[idx]), textcoords="offset points",
                    xytext=(0, 7), ha='center', fontsize=7)
    ax.set_title(f"Sparse EEG Graph — Subject {subject_id}")
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout()
    _save(fig, f"sparse_graph_subject_{subject_id}")


def plot_hodge_spectrum(eigenvalues, subject_id):
    """Eigenvalue index vs eigenvalue."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stem(range(len(eigenvalues)), eigenvalues, linefmt='C0-', markerfmt='C0o', basefmt='k-')
    ax.set_xlabel("Eigenvalue Index")
    ax.set_ylabel("$\\lambda$")
    ax.set_title(f"Hodge 1-Laplacian Spectrum — Subject {subject_id}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, f"hodge_spectrum_subject_{subject_id}")


def plot_accuracy_comparison(summary_df):
    """Bar chart comparing mean accuracy across Part II methods."""
    fig, ax = plt.subplots(figsize=(11, 6))
    methods = summary_df['method'].values
    means = summary_df['mean_accuracy'].values
    stds = summary_df['std_accuracy'].values

    bars = ax.bar(range(len(methods)), means, yerr=stds, capsize=4,
                  color='steelblue', edgecolor='k', alpha=0.85)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Part II — Method Comparison (mean ± std over subjects)")
    ax.axhline(0.5, color='r', linestyle='--', alpha=0.5, label='Chance')
    ax.set_ylim([0.4, 1.0])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save(fig, "part2_accuracy_comparison")


def plot_subjectwise_accuracy(subject_df, methods_to_plot=None):
    """Line plot of per-subject accuracy for selected methods."""
    if methods_to_plot is None:
        methods_to_plot = subject_df['method'].unique()

    fig, ax = plt.subplots(figsize=(10, 5))
    for m in methods_to_plot:
        d = subject_df[subject_df['method'] == m].sort_values('subject')
        ax.plot(d['subject'], d['accuracy'], marker='o', label=m)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Accuracy")
    ax.set_title("Subject-wise Part II Accuracy")
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "subjectwise_part2_accuracy")


def plot_hodge_energy_by_class(energy_train, y_train, subject_id, flow_label="phase"):
    """
    Boxplots of normalised exact / coexact / harmonic energy by class.
    energy_train : (trials, bands, 6)
    """
    # Average across bands, use normalised columns 3,4,5
    avg_energy = np.mean(energy_train[:, :, 3:6], axis=1)  # (trials, 3)
    labels_str = ['Exact', 'Coexact', 'Harmonic']

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for idx, (ax, lbl) in enumerate(zip(axes, labels_str)):
        data_c0 = avg_energy[y_train == 0, idx]
        data_c1 = avg_energy[y_train == 1, idx]
        ax.boxplot([data_c0, data_c1], labels=['Left', 'Right'])
        ax.set_title(lbl)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Normalised Energy")
    fig.suptitle(f"Hodge Subspace Energies ({flow_label}) by Class — Subject {subject_id}",
                 fontsize=11)
    plt.tight_layout()
    _save(fig, f"hodge_energy_by_class_{flow_label}_subject_{subject_id}")


def plot_hodge_energy_comparison(grad_energies, sinphase_energies, dwpli_energies, subject_id):
    """
    Grouped bar chart comparing exact/coexact/harmonic energy fractions
    across gradient, sin-phase, and dWPLI flow types for a single subject.
    """
    components = ['Exact', 'Coexact', 'Harmonic']
    grad_vals = [
        grad_energies['gradient_avg_exact'],
        grad_energies['gradient_avg_coexact'],
        grad_energies['gradient_avg_harmonic'],
    ]
    sin_vals = [
        sinphase_energies['sinphase_avg_exact'],
        sinphase_energies['sinphase_avg_coexact'],
        sinphase_energies['sinphase_avg_harmonic'],
    ]
    dwpli_vals = [
        dwpli_energies['dwpli_avg_exact'],
        dwpli_energies['dwpli_avg_coexact'],
        dwpli_energies['dwpli_avg_harmonic'],
    ]

    x = np.arange(len(components))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, grad_vals, width, label='Gradient', color='#4C72B0', edgecolor='k')
    ax.bar(x, sin_vals, width, label='Sin-phase', color='#DD8452', edgecolor='k')
    ax.bar(x + width, dwpli_vals, width, label='dWPLI', color='#55A868', edgecolor='k')

    ax.set_xticks(x)
    ax.set_xticklabels(components)
    ax.set_ylabel("Normalised Energy Fraction")
    ax.set_title(f"Hodge Subspace Energy Comparison — Subject {subject_id}")
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save(fig, f"hodge_energy_comparison_subject_{subject_id}")


def plot_complex_size(complex_stats_df):
    """Bar chart of edges/triangles by subject."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    subjects = complex_stats_df['subject'].values
    axes[0].bar(subjects, complex_stats_df['n_edges'], color='steelblue', edgecolor='k')
    axes[0].set_xlabel("Subject")
    axes[0].set_ylabel("# Edges")
    axes[0].set_title("Number of Edges")

    axes[1].bar(subjects, complex_stats_df['n_triangles'], color='salmon', edgecolor='k')
    axes[1].set_xlabel("Subject")
    axes[1].set_ylabel("# Triangles")
    axes[1].set_title("Number of Triangles")

    plt.tight_layout()
    _save(fig, "complex_size_by_subject")
