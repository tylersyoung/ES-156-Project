"""
experiments_graph_sensitivity.py
Sensitivity analysis for graph construction.
Sweeps k-NN parameter and similarity measures.
"""

import os, logging
import numpy as np
import pandas as pd
from scipy import sparse, linalg as la
from sklearn.covariance import EmpiricalCovariance

import config_part2 as cfg
from simplicial_graph import topk_sparsify, extract_edges, extract_triangles, compute_geometry_similarity
from boundary_matrices import build_B1, build_B2
from hodge_features import build_hodge_laplacian, hodge_eigendecomposition, build_graph_laplacian, graph_spectral_features
from edge_flows import node_to_edge_flows, compute_dwpli_edge_flows
from classifiers_part2 import evaluate_feature_set
from experiments_part2 import _load_part1

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def compute_pli_similarity(X_fb):
    """
    Compute Phase Lag Index (PLI) similarity matrix.
    X_fb: (trials, bands, channels, samples)
    """
    from scipy.signal import hilbert
    trials, bands, channels, samples = X_fb.shape
    
    analytic = hilbert(X_fb, axis=-1)
    phi = np.angle(analytic)
    
    pli = np.zeros((channels, channels))
    
    for b in range(bands):
        for t in range(trials):
            for i in range(channels):
                for j in range(i+1, channels):
                    d_phi = phi[t, b, i, :] - phi[t, b, j, :]
                    val = np.abs(np.mean(np.sign(np.sin(d_phi))))
                    pli[i, j] += val
                    pli[j, i] += val
                    
    pli /= (trials * bands)
    return pli

def compute_partial_correlation(A_train):
    """
    Compute partial correlation from bandpower features.
    """
    trials, bands, channels = A_train.shape
    V = A_train.transpose(2, 0, 1).reshape(channels, -1).T  # (trials*bands, channels)
    
    emp_cov = EmpiricalCovariance().fit(V)
    prec = emp_cov.precision_
    
    d = np.diag(prec)
    pcorr = np.zeros_like(prec)
    
    for i in range(channels):
        for j in range(channels):
            if i != j:
                pcorr[i, j] = -prec[i, j] / np.sqrt(d[i] * d[j])
                
    pcorr = np.abs(pcorr)
    np.fill_diagonal(pcorr, 0.0)
    return pcorr

def compute_abs_pearson(A_train):
    trials, bands, channels = A_train.shape
    V = A_train.transpose(2, 0, 1).reshape(channels, -1)
    FC = np.corrcoef(V)
    FC = np.nan_to_num(FC, nan=0.0)
    FC = np.abs(FC)
    np.fill_diagonal(FC, 0.0)
    return FC

def main():
    os.makedirs(cfg.results_dir, exist_ok=True)

    
    k_grid = [3, 4, 6, 8]
    metrics = ["abs_pearson", "pli", "geometry", "partial_corr"]
    
    rows = []
    
    for subj in range(1, 10):
        logging.info(f"Subject {subj}")
        p1 = _load_part1(subj)
        A_train_fb = p1['A_train_fb']
        A_test_fb = p1['A_test_fb']
        X_train_fb = p1['X_train_fb']
        X_test_fb = p1['X_test_fb']
        y_train = p1['y_train']
        y_test = p1['y_test']
        channel_names = p1['channel_names']
        N = len(channel_names)
        B = A_train_fb.shape[1]
        R_tr, R_te = len(y_train), len(y_test)
        
        # Precompute similarity matrices
        W_dict = {}
        W_dict["abs_pearson"] = compute_abs_pearson(A_train_fb)
        W_dict["pli"] = compute_pli_similarity(X_train_fb)
        W_dict["partial_corr"] = compute_partial_correlation(A_train_fb)
        GEO, _ = compute_geometry_similarity(channel_names)
        W_dict["geometry"] = GEO
        
        all_possible_edges = [(i, j) for i in range(N) for j in range(i+1, N)]
        print("  Precomputing dWPLI for all possible edges to speed up sensitivity analysis...")
        Y_dwpli_all_train = compute_dwpli_edge_flows(X_train_fb, all_possible_edges)
        Y_dwpli_all_test = compute_dwpli_edge_flows(X_test_fb, all_possible_edges)
        edge_to_idx = {e: idx for idx, e in enumerate(all_possible_edges)}
        
        for metric in metrics:
            W = W_dict[metric]
            w_max = np.max(W)
            if w_max > 0:
                W = W / w_max
                
            for k in k_grid:
                A_sparse = topk_sparsify(W, k)
                edges = extract_edges(A_sparse)
                triangles = extract_triangles(edges, A_sparse)
                
                n_edges = len(edges)
                n_triangles = len(triangles)
                
                if n_edges == 0:
                    continue
                    
                B1 = build_B1(N, edges)
                B2 = build_B2(edges, triangles)
                _, _, L1, _ = build_hodge_laplacian(B1, B2)
                
                # Harmonic dimension
                evals, U = hodge_eigendecomposition(L1)
                n_zero = int(np.sum(evals < 1e-8))
                
                # Node baseline
                F_train_node = A_train_fb.reshape(R_tr, B * N)
                F_test_node = A_test_fb.reshape(R_te, B * N)
                res_node = evaluate_feature_set(F_train_node, y_train, F_test_node, y_test, "Node BP")
                
                # Graph Spectral
                _, _, V = build_graph_laplacian(A_sparse)
                Ahat_train = graph_spectral_features(A_train_fb, V).reshape(R_tr, B * N)
                Ahat_test = graph_spectral_features(A_test_fb, V).reshape(R_te, B * N)
                res_graph = evaluate_feature_set(Ahat_train, y_train, Ahat_test, y_test, "Graph Spectral")
                
                # Gradient edge flow
                Y_grad_train = node_to_edge_flows(A_train_fb, edges).reshape(R_tr, B * n_edges)
                Y_grad_test = node_to_edge_flows(A_test_fb, edges).reshape(R_te, B * n_edges)
                res_grad = evaluate_feature_set(Y_grad_train, y_train, Y_grad_test, y_test, "Gradient Edge")
                
                # dWPLI Phase edge flow
                edge_indices = [edge_to_idx[e] for e in edges]
                Y_phase_train = Y_dwpli_all_train[:, :, edge_indices].reshape(R_tr, B * n_edges)
                Y_phase_test = Y_dwpli_all_test[:, :, edge_indices].reshape(R_te, B * n_edges)
                res_phase = evaluate_feature_set(Y_phase_train, y_train, Y_phase_test, y_test, "Phase Edge (dWPLI)")
                
                rows.append({
                    "subject": subj,
                    "metric": metric,
                    "k": k,
                    "n_edges": n_edges,
                    "n_triangles": n_triangles,
                    "dim_ker_L1": n_zero,
                    "Node BP Acc": res_node['accuracy'],
                    "Graph Spec Acc": res_graph['accuracy'],
                    "Gradient Edge Acc": res_grad['accuracy'],
                    "Phase Edge Acc": res_phase['accuracy']
                })
                
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.results_dir, "graph_sensitivity_full.csv"), index=False)
    
    summary = df.groupby(["metric", "k"]).agg(
        mean_edges=("n_edges", "mean"),
        mean_triangles=("n_triangles", "mean"),
        mean_ker_L1=("dim_ker_L1", "mean"),
        acc_node=("Node BP Acc", "mean"),
        acc_graph=("Graph Spec Acc", "mean"),
        acc_grad=("Gradient Edge Acc", "mean"),
        acc_phase=("Phase Edge Acc", "mean")
    ).reset_index()
    
    summary.to_csv(os.path.join(cfg.results_dir, "graph_sensitivity_summary.csv"), index=False)

    logging.info(f"\n{summary}")

if __name__ == '__main__':
    main()
