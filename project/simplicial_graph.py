"""
simplicial_graph.py
Build a sparse graph from training-only node features and optional electrode geometry.
"""

import numpy as np
import mne
from scipy.spatial.distance import pdist, squareform
import config_part2 as cfg


def compute_functional_connectivity(A_train):
    """
    Compute absolute Pearson correlation between channels using training data only.

    Parameters
    ----------
    A_train : ndarray, shape (trials, bands, channels)
        Training-set node-level log-bandpower features.

    Returns
    -------
    FC : ndarray, shape (channels, channels)
        Absolute Pearson correlation matrix with zero diagonal.
    """
    n_trials, n_bands, n_channels = A_train.shape

    # Flatten each channel across trials and bands -> (trials*bands,)
    V = A_train.transpose(2, 0, 1).reshape(n_channels, -1)  # (channels, trials*bands)

    # Pearson correlation matrix
    FC = np.corrcoef(V)

    # Handle NaN (constant channels)
    FC = np.nan_to_num(FC, nan=0.0)

    # Take absolute value
    FC = np.abs(FC)

    # Zero diagonal
    np.fill_diagonal(FC, 0.0)

    return FC


def compute_geometry_similarity(channel_names, sigma=None):
    """
    Compute Gaussian-RBF similarity from standard 10-05 electrode positions.

    Parameters
    ----------
    channel_names : list of str
        EEG channel names in order.
    sigma : float or None
        RBF bandwidth. If None, uses median distance.

    Returns
    -------
    GEO : ndarray, shape (channels, channels)
        Geometry similarity with zero diagonal.
    pos_3d : ndarray, shape (channels, 3)
        3D electrode coordinates.
    """
    montage = mne.channels.make_standard_montage('standard_1005')
    info = mne.create_info(ch_names=channel_names, sfreq=250, ch_types='eeg')
    info.set_montage(montage)

    pos_3d = np.array([
        info.get_montage().get_positions()['ch_pos'][ch]
        for ch in channel_names
    ])

    # Pairwise Euclidean distances
    dist = squareform(pdist(pos_3d, metric='euclidean'))

    # Normalize to [0, 1]
    d_max = np.max(dist)
    if d_max > 0:
        dist_norm = dist / d_max
    else:
        dist_norm = dist

    # RBF kernel
    if sigma is None:
        # Use median of upper-triangle distances
        triu_idx = np.triu_indices_from(dist_norm, k=1)
        sigma = float(np.median(dist_norm[triu_idx]))
        if sigma < 1e-12:
            sigma = cfg.geo_sigma

    GEO = np.exp(- dist_norm ** 2 / (sigma ** 2))
    np.fill_diagonal(GEO, 0.0)

    return GEO, pos_3d


def build_hybrid_weight_matrix(FC, GEO=None, lambda_geo=None):
    """
    Combine functional connectivity and geometry into a single weight matrix.

    Parameters
    ----------
    FC : ndarray, shape (N, N)
    GEO : ndarray, shape (N, N) or None
    lambda_geo : float or None

    Returns
    -------
    W : ndarray, shape (N, N), values in [0, 1]
    """
    if GEO is not None and lambda_geo is not None and lambda_geo > 0:
        W = lambda_geo * GEO + (1.0 - lambda_geo) * FC
    else:
        W = FC.copy()

    # Normalise to [0, 1]
    w_max = np.max(W)
    if w_max > 0:
        W = W / w_max

    np.fill_diagonal(W, 0.0)
    return W


def topk_sparsify(W, k):
    """
    Symmetric top-k sparsification.

    For each node keep the k strongest edges, then symmetrise.

    Parameters
    ----------
    W : ndarray, shape (N, N)
    k : int

    Returns
    -------
    A_sparse : ndarray, shape (N, N), symmetric binary adjacency.
    """
    N = W.shape[0]
    A_topk = np.zeros_like(W)

    for i in range(N):
        row = W[i].copy()
        row[i] = -np.inf  # exclude self
        top_indices = np.argsort(row)[-k:]
        A_topk[i, top_indices] = 1.0

    # Symmetrise (union)
    A_sparse = np.maximum(A_topk, A_topk.T)
    np.fill_diagonal(A_sparse, 0.0)

    return A_sparse


def extract_edges(A_sparse):
    """
    Extract oriented edge list from symmetric adjacency.
    Orientation: i -> j where i < j (deterministic).

    Returns
    -------
    edges : list of (int, int)
    """
    N = A_sparse.shape[0]
    edges = []
    for i in range(N):
        for j in range(i + 1, N):
            if A_sparse[i, j] > 0:
                edges.append((i, j))
    return edges


def extract_triangles(edges, A_sparse):
    """
    Find all 3-cliques (filled triangles) in the sparse graph.
    Orientation: i < j < k.

    Returns
    -------
    triangles : list of (int, int, int)
    """
    edge_set = set(edges)
    triangles = []

    for (i, j) in edges:
        # Find common neighbours k > j
        N = A_sparse.shape[0]
        for k in range(j + 1, N):
            if (i, k) in edge_set and (j, k) in edge_set:
                triangles.append((i, j, k))

    return triangles


def build_sparse_graph(A_train, channel_names, k=None, lambda_geo=None):
    """
    Parameters
    ----------
    A_train : ndarray (trials, bands, channels)
    channel_names : list of str
    k : int or None (defaults to config)
    lambda_geo : float or None (defaults to config)

    Returns
    -------
    graph_info : dict with keys
        FC, GEO, W, A_sparse, edges, triangles, pos_3d, k, lambda_geo,
        n_edges, n_triangles, density
    """
    if k is None:
        k = cfg.default_k_neighbors
    if lambda_geo is None:
        lambda_geo = cfg.default_lambda_geometry

    N = len(channel_names)

    # Functional connectivity (training only)
    FC = compute_functional_connectivity(A_train)

    # Geometry
    try:
        GEO, pos_3d = compute_geometry_similarity(channel_names, sigma=cfg.geo_sigma)
    except Exception as e:
        print(f"  [WARN] Could not compute geometry: {e}. Using FC only.")
        GEO, pos_3d = None, None
        lambda_geo = 0.0

    # Hybrid weights
    W = build_hybrid_weight_matrix(FC, GEO, lambda_geo)

    # Sparsify
    A_sparse = topk_sparsify(W, k)

    # Extract simplicial elements
    edges = extract_edges(A_sparse)
    triangles = extract_triangles(edges, A_sparse)

    n_edges = len(edges)
    n_triangles = len(triangles)
    max_edges = N * (N - 1) // 2
    density = n_edges / max_edges if max_edges > 0 else 0.0

    # Auto-increase k if no triangles
    if n_triangles == 0 and k < N - 1:
        print(f"  [WARN] k={k} produced 0 triangles. Trying k={k+1}.")
        return build_sparse_graph(A_train, channel_names, k=k + 1, lambda_geo=lambda_geo)

    return {
        'FC': FC,
        'GEO': GEO,
        'W': W,
        'A_sparse': A_sparse,
        'edges': edges,
        'triangles': triangles,
        'pos_3d': pos_3d,
        'k': k,
        'lambda_geo': lambda_geo,
        'n_edges': n_edges,
        'n_triangles': n_triangles,
        'density': density,
    }
