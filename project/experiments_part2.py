"""
experiments_part2.py
Subject-level Part II experiment loop: graph construction, simplicial lifting,
Hodge feature extraction (gradient + dual phase-lag flows), classification, and aggregation.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import sparse

import config_part2 as cfg
from simplicial_graph import build_sparse_graph
from boundary_matrices import build_B1, build_B2, verify_chain_condition
from edge_flows import (node_to_edge_flows, compute_sinphase_edge_flows,
                         compute_dwpli_edge_flows)
from hodge_features import (
    build_hodge_laplacian,
    hodge_eigendecomposition,
    spectral_coefficients,
    compute_subspace_bases,
    verify_subspace_orthogonality,
    compute_hodge_energy_features,
    build_graph_laplacian,
    graph_spectral_features,
)
from classifiers_part2 import evaluate_feature_set
from save_outputs_part2 import save_subject_part2
import plotting_part2 as plotting


def _load_part1(subject_id):
    """Load Part I outputs for a single subject."""
    d = f"processed/subject_{subject_id}"
    A_train_fb = np.load(os.path.join(d, "A_train_filterbank.npy"))
    A_test_fb = np.load(os.path.join(d, "A_test_filterbank.npy"))
    A_train_broad = np.load(os.path.join(d, "A_train_broad.npy"))
    A_test_broad = np.load(os.path.join(d, "A_test_broad.npy"))
    y_train = np.load(os.path.join(d, "y_train.npy"))
    y_test = np.load(os.path.join(d, "y_test.npy"))

    # Load filtered EEG for phase-lag computation
    X_train_fb = np.load(os.path.join(d, "X_train_filterbank.npy"))
    X_test_fb = np.load(os.path.join(d, "X_test_filterbank.npy"))

    with open(os.path.join(d, "channel_names.json")) as f:
        channel_names = json.load(f)

    return {
        'A_train_fb': A_train_fb,
        'A_test_fb': A_test_fb,
        'A_train_broad': A_train_broad,
        'A_test_broad': A_test_broad,
        'X_train_fb': X_train_fb,
        'X_test_fb': X_test_fb,
        'y_train': y_train,
        'y_test': y_test,
        'channel_names': channel_names,
    }


def _avg_normalized_energies(energy, label):
    """
    Compute mean normalised exact/coexact/harmonic energies
    averaged over all trials and bands.

    energy : (trials, bands, 6) — columns 3,4,5 are normalised e_exact, e_coexact, e_harm
    Returns dict.
    """
    avg = np.mean(energy[:, :, 3:6], axis=(0, 1))  # (3,)
    return {
        f'{label}_avg_exact': float(avg[0]),
        f'{label}_avg_coexact': float(avg[1]),
        f'{label}_avg_harmonic': float(avg[2]),
    }


def run_subject(subject_id):
    """
    Full Part II pipeline for one subject.

    Returns
    -------
    results : list of dict   (one per method)
    complex_stats : dict      (graph / complex metadata)
    """
    print(f"\n{'='*60}")
    print(f"  Part II — Subject {subject_id}")
    print(f"{'='*60}")
    p1 = _load_part1(subject_id)
    A_train_fb = p1['A_train_fb']   # (trials, bands, channels)
    A_test_fb = p1['A_test_fb']
    X_train_fb = p1['X_train_fb']   # (trials, bands, channels, samples)
    X_test_fb = p1['X_test_fb']
    y_train = p1['y_train']
    y_test = p1['y_test']
    channel_names = p1['channel_names']

    N = len(channel_names)
    B = A_train_fb.shape[1]
    print(f"  N={N}, B={B}, train={len(y_train)}, test={len(y_test)}")

    assert A_train_fb.ndim == 3 and A_train_fb.shape[2] == N
    assert X_train_fb.ndim == 4 and X_train_fb.shape[1] == B and X_train_fb.shape[2] == N
    assert set(np.unique(y_train)).issubset({0, 1})
    graph = build_sparse_graph(A_train_fb, channel_names,
                               k=cfg.default_k_neighbors,
                               lambda_geo=cfg.default_lambda_geometry)
    edges = graph['edges']
    triangles = graph['triangles']
    n_edges = graph['n_edges']
    n_triangles = graph['n_triangles']
    print(f"  Graph: k={graph['k']}, edges={n_edges}, triangles={n_triangles}, "
          f"density={graph['density']:.3f}")
    B1 = build_B1(N, edges)
    B2 = build_B2(edges, triangles)
    assert B1.shape == (N, n_edges), f"B1 shape {B1.shape}"
    assert B2.shape == (n_edges, n_triangles), f"B2 shape {B2.shape}"

    chain_max, chain_ok = verify_chain_condition(B1, B2)
    print(f"  Chain B1@B2=0 check: max_abs={chain_max:.2e}, passed={chain_ok}")
    assert chain_ok, "Chain condition B1 @ B2 = 0 FAILED!"
    L_down, L_up, L1, sym_err = build_hodge_laplacian(B1, B2)
    print(f"  L1 symmetry error: {sym_err:.2e}")
    assert sym_err < 1e-10

    eigenvalues, U = hodge_eigendecomposition(L1)
    n_zero = int(np.sum(eigenvalues < 1e-8))
    print(f"  Hodge spectrum: min={eigenvalues[0]:.4e}, max={eigenvalues[-1]:.4e}, "
          f"n_zero={n_zero}")
    assert eigenvalues[0] >= -1e-8, "L1 not PSD!"
    Q_exact, Q_coexact, Q_harm = compute_subspace_bases(B1, B2, eigenvalues, U)
    ortho = verify_subspace_orthogonality(Q_exact, Q_coexact, Q_harm)
    print(f"  Subspace orthogonality: {ortho}")
    Y_grad_train = node_to_edge_flows(A_train_fb, edges)
    Y_grad_test = node_to_edge_flows(A_test_fb, edges)
    assert Y_grad_train.shape == (len(y_train), B, n_edges)
    print("  Computing sin-phase edge flows (Hilbert transform)...")
    Y_sinphase_train = compute_sinphase_edge_flows(X_train_fb, edges)
    Y_sinphase_test = compute_sinphase_edge_flows(X_test_fb, edges)
    assert Y_sinphase_train.shape == (len(y_train), B, n_edges)
    print("  Computing dWPLI edge flows (cross-spectrum)...")
    Y_dwpli_train = compute_dwpli_edge_flows(X_train_fb, edges)
    Y_dwpli_test = compute_dwpli_edge_flows(X_test_fb, edges)
    assert Y_dwpli_train.shape == (len(y_train), B, n_edges)
    print(f"  dWPLI range: [{Y_dwpli_train.min():.4f}, {Y_dwpli_train.max():.4f}]")
    Yhat_grad_train = spectral_coefficients(Y_grad_train, U)
    Yhat_grad_test = spectral_coefficients(Y_grad_test, U)

    energy_grad_train = compute_hodge_energy_features(Y_grad_train, Q_exact, Q_coexact, Q_harm)
    energy_grad_test = compute_hodge_energy_features(Y_grad_test, Q_exact, Q_coexact, Q_harm)
    Yhat_sinphase_train = spectral_coefficients(Y_sinphase_train, U)
    Yhat_sinphase_test = spectral_coefficients(Y_sinphase_test, U)

    energy_sinphase_train = compute_hodge_energy_features(
        Y_sinphase_train, Q_exact, Q_coexact, Q_harm)
    energy_sinphase_test = compute_hodge_energy_features(
        Y_sinphase_test, Q_exact, Q_coexact, Q_harm)
    Yhat_dwpli_train = spectral_coefficients(Y_dwpli_train, U)
    Yhat_dwpli_test = spectral_coefficients(Y_dwpli_test, U)

    energy_dwpli_train = compute_hodge_energy_features(
        Y_dwpli_train, Q_exact, Q_coexact, Q_harm)
    energy_dwpli_test = compute_hodge_energy_features(
        Y_dwpli_test, Q_exact, Q_coexact, Q_harm)
    grad_energies = _avg_normalized_energies(energy_grad_train, 'gradient')
    sinphase_energies = _avg_normalized_energies(energy_sinphase_train, 'sinphase')
    dwpli_energies = _avg_normalized_energies(energy_dwpli_train, 'dwpli')

    print(f"  Gradient flow energies (avg normalised):")
    print(f"    exact={grad_energies['gradient_avg_exact']:.4f}, "
          f"coexact={grad_energies['gradient_avg_coexact']:.4f}, "
          f"harmonic={grad_energies['gradient_avg_harmonic']:.4f}")
    print(f"  Sin-phase flow energies (avg normalised):")
    print(f"    exact={sinphase_energies['sinphase_avg_exact']:.4f}, "
          f"coexact={sinphase_energies['sinphase_avg_coexact']:.4f}, "
          f"harmonic={sinphase_energies['sinphase_avg_harmonic']:.4f}")
    print(f"  dWPLI flow energies (avg normalised):")
    print(f"    exact={dwpli_energies['dwpli_avg_exact']:.4f}, "
          f"coexact={dwpli_energies['dwpli_avg_coexact']:.4f}, "
          f"harmonic={dwpli_energies['dwpli_avg_harmonic']:.4f}")

    # Validate: gradient should be ~100% exact
    assert grad_energies['gradient_avg_exact'] > 0.99, \
        f"Gradient flow exact energy unexpectedly low: {grad_energies['gradient_avg_exact']:.4f}"

    # Report non-exact energy fractions
    sinphase_non_exact = sinphase_energies['sinphase_avg_coexact'] + sinphase_energies['sinphase_avg_harmonic']
    dwpli_non_exact = dwpli_energies['dwpli_avg_coexact'] + dwpli_energies['dwpli_avg_harmonic']
    print(f"  Sin-phase non-exact energy fraction: {sinphase_non_exact:.4f}")
    print(f"  dWPLI non-exact energy fraction: {dwpli_non_exact:.4f}")
    L0, eigvals0, V = build_graph_laplacian(graph['A_sparse'])
    Ahat_train = graph_spectral_features(A_train_fb, V)
    Ahat_test = graph_spectral_features(A_test_fb, V)
    R_tr, R_te = len(y_train), len(y_test)

    # A. Node BP baseline
    F_train_node = A_train_fb.reshape(R_tr, B * N)
    F_test_node = A_test_fb.reshape(R_te, B * N)

    # B. Graph spectral baseline
    F_train_graph = Ahat_train.reshape(R_tr, B * N)
    F_test_graph = Ahat_test.reshape(R_te, B * N)

    # C. Gradient edge-flow
    F_train_grad = Y_grad_train.reshape(R_tr, B * n_edges)
    F_test_grad = Y_grad_test.reshape(R_te, B * n_edges)

    # D. Sin-phase edge-flow (secondary)
    F_train_sinphase = Y_sinphase_train.reshape(R_tr, B * n_edges)
    F_test_sinphase = Y_sinphase_test.reshape(R_te, B * n_edges)

    # E. dWPLI edge-flow (primary)
    F_train_dwpli = Y_dwpli_train.reshape(R_tr, B * n_edges)
    F_test_dwpli = Y_dwpli_test.reshape(R_te, B * n_edges)

    # F. Full Hodge spectral on dWPLI flows
    F_train_hodge_dwpli_full = Yhat_dwpli_train.reshape(R_tr, B * n_edges)
    F_test_hodge_dwpli_full = Yhat_dwpli_test.reshape(R_te, B * n_edges)

    # G. Hodge energy on dWPLI flows
    F_train_hodge_dwpli_energy = energy_dwpli_train.reshape(R_tr, B * 6)
    F_test_hodge_dwpli_energy = energy_dwpli_test.reshape(R_te, B * 6)
    results = []

    # 1. Node BP + SVM
    results.append(evaluate_feature_set(
        F_train_node, y_train, F_test_node, y_test, "Node BP + SVM"))

    # 2. Gradient edge-flow + SVM
    results.append(evaluate_feature_set(
        F_train_grad, y_train, F_test_grad, y_test, "Gradient edge-flow + SVM"))

    # 3. Sin-phase edge-flow + SVM (secondary)
    results.append(evaluate_feature_set(
        F_train_sinphase, y_train, F_test_sinphase, y_test,
        "Phase edge-flow (sin) + SVM"))

    # 4. dWPLI edge-flow + SVM (primary)
    results.append(evaluate_feature_set(
        F_train_dwpli, y_train, F_test_dwpli, y_test,
        "Phase edge-flow (dWPLI) + SVM"))

    # 5. Full Hodge spectral on dWPLI-flow + SVM
    results.append(evaluate_feature_set(
        F_train_hodge_dwpli_full, y_train, F_test_hodge_dwpli_full, y_test,
        "Full Hodge spectral (dWPLI) + SVM"))

    # 6. Hodge energy on dWPLI-flow + SVM
    results.append(evaluate_feature_set(
        F_train_hodge_dwpli_energy, y_train, F_test_hodge_dwpli_energy, y_test,
        "Hodge energy (dWPLI) + SVM"))

    # 7. Compact Hodge k=8 on dWPLI-flow + SVM
    k_compact = min(8, n_edges)
    Yhat_dwpli_compact_tr = Yhat_dwpli_train[:, :, :k_compact].reshape(R_tr, B * k_compact)
    Yhat_dwpli_compact_te = Yhat_dwpli_test[:, :, :k_compact].reshape(R_te, B * k_compact)
    F_compact_dwpli_tr = np.hstack([F_train_hodge_dwpli_energy, Yhat_dwpli_compact_tr])
    F_compact_dwpli_te = np.hstack([F_test_hodge_dwpli_energy, Yhat_dwpli_compact_te])
    results.append(evaluate_feature_set(
        F_compact_dwpli_tr, y_train, F_compact_dwpli_te, y_test,
        "Compact Hodge k=8 (dWPLI) + SVM"))

    # --- Additional: Graph spectral baseline
    results.append(evaluate_feature_set(
        F_train_graph, y_train, F_test_graph, y_test, "Graph spectral + SVM"))

    # --- Additional: Truncated Hodge spectral on dWPLI flows
    for k in cfg.spectral_k_grid:
        if k > n_edges:
            continue
        Yhat_k_tr = Yhat_dwpli_train[:, :, :k].reshape(R_tr, B * k)
        Yhat_k_te = Yhat_dwpli_test[:, :, :k].reshape(R_te, B * k)
        results.append(evaluate_feature_set(
            Yhat_k_tr, y_train, Yhat_k_te, y_test,
            f"Hodge spectral k={k} (dWPLI) + SVM"))
    print("  Computing random graph null models (20 iterations)...")
    import random
    from simplicial_graph import extract_triangles
    n_random = 20
    random_graph_accs = []
    random_hodge_accs = []
    
    all_possible_edges = [(i, j) for i in range(N) for j in range(i+1, N)]
    
    # Precompute dWPLI for ALL possible edges to save time
    print("  Precomputing dWPLI for all possible edges to speed up null models...")
    Y_dwpli_all_train = compute_dwpli_edge_flows(X_train_fb, all_possible_edges)
    Y_dwpli_all_test = compute_dwpli_edge_flows(X_test_fb, all_possible_edges)
    edge_to_idx = {e: idx for idx, e in enumerate(all_possible_edges)}
    
    for r_idx in range(n_random):
        # 1. Generate random graph with same number of edges
        rand_edges = random.sample(all_possible_edges, n_edges)
        rand_edges.sort()
        
        # Build A_sparse
        A_rand = np.zeros((N, N))
        for (i, j) in rand_edges:
            A_rand[i, j] = 1.0
            A_rand[j, i] = 1.0
            
        # Graph Laplacian baseline
        _, _, V_rand = build_graph_laplacian(A_rand)
        Ahat_train_rand = graph_spectral_features(A_train_fb, V_rand).reshape(R_tr, B * N)
        Ahat_test_rand = graph_spectral_features(A_test_fb, V_rand).reshape(R_te, B * N)
        
        res_g = evaluate_feature_set(Ahat_train_rand, y_train, Ahat_test_rand, y_test, "Random graph (null) + SVM")
        random_graph_accs.append(res_g)
        
        # 2. Hodge spectral on random graph
        rand_triangles = extract_triangles(rand_edges, A_rand)
        B1_r = build_B1(N, rand_edges)
        B2_r = build_B2(rand_edges, rand_triangles)
        _, _, L1_r, _ = build_hodge_laplacian(B1_r, B2_r)
        _, U_r = hodge_eigendecomposition(L1_r)
        
        # dWPLI flows on random edges (from precomputed)
        rand_edge_indices = [edge_to_idx[e] for e in rand_edges]
        Y_dwpli_train_r = Y_dwpli_all_train[:, :, rand_edge_indices]
        Y_dwpli_test_r = Y_dwpli_all_test[:, :, rand_edge_indices]
        
        Yhat_dwpli_train_r = spectral_coefficients(Y_dwpli_train_r, U_r).reshape(R_tr, B * n_edges)
        Yhat_dwpli_test_r = spectral_coefficients(Y_dwpli_test_r, U_r).reshape(R_te, B * n_edges)
        
        res_h = evaluate_feature_set(Yhat_dwpli_train_r, y_train, Yhat_dwpli_test_r, y_test, "Random Hodge spectral (null) + SVM")
        random_hodge_accs.append(res_h)

    # Average the random graph results
    avg_rand_g = {
        'method': "Random graph (null) + SVM",
        'feature_dim': B * N,
        'accuracy': np.mean([r['accuracy'] for r in random_graph_accs]),
        'balanced_accuracy': np.mean([r['balanced_accuracy'] for r in random_graph_accs]),
        'macro_f1': np.mean([r['macro_f1'] for r in random_graph_accs]),
        'best_C': None
    }
    results.append(avg_rand_g)

    avg_rand_h = {
        'method': "Random Hodge spectral (null) + SVM",
        'feature_dim': B * n_edges,
        'accuracy': np.mean([r['accuracy'] for r in random_hodge_accs]),
        'balanced_accuracy': np.mean([r['balanced_accuracy'] for r in random_hodge_accs]),
        'macro_f1': np.mean([r['macro_f1'] for r in random_hodge_accs]),
        'best_C': None
    }
    results.append(avg_rand_h)

    # Stamp subject and complex info
    for r in results:
        r['subject'] = subject_id
        r['n_edges'] = n_edges
        r['n_triangles'] = n_triangles
        r['chain_condition_max_abs'] = chain_max
        r['n_zero_eigenvalues'] = n_zero
    plotting.plot_adjacency(graph['A_sparse'], channel_names, subject_id)
    plotting.plot_sparse_graph(graph['pos_3d'], edges, channel_names, subject_id)
    plotting.plot_hodge_spectrum(eigenvalues, subject_id)
    # Energy boxplots for dWPLI flows (the primary phase-lag estimator)
    plotting.plot_hodge_energy_by_class(energy_dwpli_train, y_train, subject_id,
                                         flow_label="dWPLI")
    # Energy comparison: gradient vs sin-phase vs dWPLI
    plotting.plot_hodge_energy_comparison(
        grad_energies, sinphase_energies, dwpli_energies, subject_id)
    save_data = {
        'FC_train.npy': graph['FC'],
        'W_train.npy': graph['W'],
        'adjacency_sparse.npy': graph['A_sparse'],
        'edges.json': edges,
        'triangles.json': triangles,
        'B1.npz': B1,
        'B2.npz': B2,
        'L_down.npz': L_down,
        'L_up.npz': L_up,
        'L1.npz': L1,
        'hodge_eigenvalues.npy': eigenvalues,
        'hodge_eigenvectors.npy': U,
        'graph_eigenvalues.npy': eigvals0,
        'graph_eigenvectors.npy': V,
        # Gradient flows
        'Y_train_grad_edgeflows.npy': Y_grad_train,
        'Y_test_grad_edgeflows.npy': Y_grad_test,
        # Sin-phase flows (secondary)
        'Y_train_sinphase_edgeflows.npy': Y_sinphase_train,
        'Y_test_sinphase_edgeflows.npy': Y_sinphase_test,
        # dWPLI flows (primary)
        'Y_train_dwpli_edgeflows.npy': Y_dwpli_train,
        'Y_test_dwpli_edgeflows.npy': Y_dwpli_test,
        # Legacy aliases (point to dWPLI as the primary phase flow)
        'Y_train_phase_edgeflows.npy': Y_dwpli_train,
        'Y_test_phase_edgeflows.npy': Y_dwpli_test,
        # Hodge spectral on dWPLI flows
        'Yhat_phase_train.npy': Yhat_dwpli_train,
        'Yhat_phase_test.npy': Yhat_dwpli_test,
        # Features
        'F_train_edge_grad.npy': F_train_grad,
        'F_test_edge_grad.npy': F_test_grad,
        'F_train_edge_sinphase.npy': F_train_sinphase,
        'F_test_edge_sinphase.npy': F_test_sinphase,
        'F_train_edge_dwpli.npy': F_train_dwpli,
        'F_test_edge_dwpli.npy': F_test_dwpli,
        'F_train_hodge_dwpli_full.npy': F_train_hodge_dwpli_full,
        'F_test_hodge_dwpli_full.npy': F_test_hodge_dwpli_full,
        'F_train_hodge_dwpli_energy.npy': F_train_hodge_dwpli_energy,
        'F_test_hodge_dwpli_energy.npy': F_test_hodge_dwpli_energy,
        'F_train_graph_full.npy': F_train_graph,
        'F_test_graph_full.npy': F_test_graph,
        'y_train.npy': y_train,
        'y_test.npy': y_test,
        'part2_metadata.json': {
            'subject': subject_id,
            'n_channels': N,
            'n_bands': B,
            'n_edges': n_edges,
            'n_triangles': n_triangles,
            'k_neighbors': graph['k'],
            'lambda_geometry': graph['lambda_geo'],
            'graph_method': cfg.graph_method,
            'chain_condition_max_abs': chain_max,
            'L1_symmetry_error': sym_err,
            'eigenvalue_min': float(eigenvalues[0]),
            'eigenvalue_max': float(eigenvalues[-1]),
            'n_zero_eigenvalues': n_zero,
            'subspace_dims': {
                'exact': Q_exact.shape[1],
                'coexact': Q_coexact.shape[1],
                'harmonic': Q_harm.shape[1],
            },
            'subspace_orthogonality': ortho,
            'energy_validation': {
                **grad_energies,
                **sinphase_energies,
                **dwpli_energies,
            },
        },
    }
    if graph['GEO'] is not None:
        save_data['GEO.npy'] = graph['GEO']

    save_subject_part2(subject_id, save_data)

    complex_stats = {
        'subject': subject_id,
        'k_neighbors': graph['k'],
        'n_edges': n_edges,
        'n_triangles': n_triangles,
        'graph_density': graph['density'],
        'n_zero_eigenvalues': n_zero,
        'chain_condition_max_abs': chain_max,
        **grad_energies,
        **sinphase_energies,
        **dwpli_energies,
    }

    return results, complex_stats
