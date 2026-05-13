"""
hodge_features.py
Build L1, compute eigendecomposition, spectral coefficients,
exact/coexact/harmonic projections, and subspace energy features.
"""

import numpy as np
from scipy import sparse, linalg as la
import config_part2 as cfg
#  Hodge 1-Laplacian

def build_hodge_laplacian(B1, B2):
    """
    Compute L_down, L_up, and L1 = B1^T B1 + B2 B2^T.

    Returns
    -------
    L_down, L_up, L1 : scipy.sparse.csr_matrix, all (n_edges, n_edges)
    symmetry_error : float
    """
    L_down = B1.T @ B1
    L_up = B2 @ B2.T
    L1 = L_down + L_up

    # Symmetry check
    diff = L1 - L1.T
    if diff.nnz > 0:
        symmetry_error = float(np.max(np.abs(diff.data)))
    else:
        symmetry_error = 0.0

    return L_down, L_up, L1, symmetry_error
#  Eigendecomposition

def hodge_eigendecomposition(L1):
    """
    Dense eigen-decomposition of L1 (acceptable for n_edges ~ 50-100).

    Returns
    -------
    eigenvalues : ndarray (n_edges,), ascending
    U : ndarray (n_edges, n_edges), columns are eigenvectors
    """
    L1_dense = L1.toarray() if sparse.issparse(L1) else L1
    eigenvalues, U = np.linalg.eigh(L1_dense)

    # Clamp tiny negatives from numerical noise
    eigenvalues = np.maximum(eigenvalues, 0.0)

    return eigenvalues, U
#  Simplicial Fourier Transform

def spectral_coefficients(Y, U):
    """
    Compute Hodge spectral coefficients: y_hat = U^T @ y for each trial/band.

    Parameters
    ----------
    Y : ndarray (trials, bands, n_edges)
    U : ndarray (n_edges, n_edges)

    Returns
    -------
    Yhat : ndarray (trials, bands, n_edges)
    """
    # Y @ U gives (trials, bands, n_edges) since last axis is the edge dim
    # We need U^T @ y for each (trial, band), which equals y @ U
    Yhat = Y @ U  # (trials, bands, n_edges)
    return Yhat
#  Hodge decomposition subspace bases

def compute_subspace_bases(B1, B2, eigenvalues, U, tol=1e-8):
    """
    Compute orthonormal bases for the three Hodge subspaces:
        im(B1^T) — exact (gradient) subspace
        im(B2)   — coexact (curl) subspace
        ker(L1)  — harmonic subspace

    Returns
    -------
    Q_exact : ndarray (n_edges, dim_exact)
    Q_coexact : ndarray (n_edges, dim_coexact)
    Q_harm : ndarray (n_edges, dim_harm)
    """
    B1T_dense = B1.T.toarray() if sparse.issparse(B1) else B1.T
    B2_dense = B2.toarray() if sparse.issparse(B2) else B2

    # Exact subspace = column space of B1^T
    Q_exact = la.orth(B1T_dense)

    # Coexact subspace = column space of B2
    if B2_dense.shape[1] > 0:
        Q_coexact = la.orth(B2_dense)
    else:
        Q_coexact = np.zeros((B1T_dense.shape[0], 0))

    # Harmonic = eigenvectors with eigenvalue ≈ 0
    harm_mask = eigenvalues < tol
    Q_harm = U[:, harm_mask]

    return Q_exact, Q_coexact, Q_harm


def verify_subspace_orthogonality(Q_exact, Q_coexact, Q_harm):
    """
    Check pairwise approximate orthogonality of the three Hodge subspaces.
    """
    results = {}
    if Q_exact.shape[1] > 0 and Q_coexact.shape[1] > 0:
        results['exact_coexact'] = float(np.max(np.abs(Q_exact.T @ Q_coexact)))
    else:
        results['exact_coexact'] = 0.0

    if Q_exact.shape[1] > 0 and Q_harm.shape[1] > 0:
        results['exact_harm'] = float(np.max(np.abs(Q_exact.T @ Q_harm)))
    else:
        results['exact_harm'] = 0.0

    if Q_coexact.shape[1] > 0 and Q_harm.shape[1] > 0:
        results['coexact_harm'] = float(np.max(np.abs(Q_coexact.T @ Q_harm)))
    else:
        results['coexact_harm'] = 0.0

    return results
#  Subspace energy features

def compute_hodge_energy_features(Y, Q_exact, Q_coexact, Q_harm, eps=1e-8):
    """
    Project each edge-flow onto exact/coexact/harmonic subspaces and
    compute energy features.

    Parameters
    ----------
    Y : ndarray (trials, bands, n_edges)

    Returns
    -------
    energy_features : ndarray (trials, bands, 6)
        For each trial/band: [E_exact, E_coexact, E_harm, e_exact, e_coexact, e_harm]
    """
    n_trials, n_bands, n_edges = Y.shape
    energy_features = np.zeros((n_trials, n_bands, 6))

    for r in range(n_trials):
        for b in range(n_bands):
            y = Y[r, b, :]

            # Projections
            if Q_exact.shape[1] > 0:
                y_exact = Q_exact @ (Q_exact.T @ y)
            else:
                y_exact = np.zeros_like(y)

            if Q_coexact.shape[1] > 0:
                y_coexact = Q_coexact @ (Q_coexact.T @ y)
            else:
                y_coexact = np.zeros_like(y)

            if Q_harm.shape[1] > 0:
                y_harm = Q_harm @ (Q_harm.T @ y)
            else:
                y_harm = np.zeros_like(y)

            # Energies
            E_exact = float(np.sum(y_exact ** 2))
            E_coexact = float(np.sum(y_coexact ** 2))
            E_harm = float(np.sum(y_harm ** 2))
            E_total = float(np.sum(y ** 2)) + eps

            energy_features[r, b, 0] = E_exact
            energy_features[r, b, 1] = E_coexact
            energy_features[r, b, 2] = E_harm
            energy_features[r, b, 3] = E_exact / E_total
            energy_features[r, b, 4] = E_coexact / E_total
            energy_features[r, b, 5] = E_harm / E_total

    return energy_features
#  Graph Laplacian baseline

def build_graph_laplacian(A_sparse):
    """
    Build the combinatorial graph Laplacian L0 = D - A.

    Returns
    -------
    L0 : ndarray (N, N)
    eigenvalues0 : ndarray (N,)
    V : ndarray (N, N), eigenvectors
    """
    D = np.diag(np.sum(A_sparse, axis=1))
    L0 = D - A_sparse

    eigenvalues0, V = np.linalg.eigh(L0)
    eigenvalues0 = np.maximum(eigenvalues0, 0.0)

    return L0, eigenvalues0, V


def graph_spectral_features(A_node, V):
    """
    Compute graph spectral features: a_hat = V^T @ a for each trial/band.

    Parameters
    ----------
    A_node : ndarray (trials, bands, channels)
    V : ndarray (channels, channels)

    Returns
    -------
    Ahat : ndarray (trials, bands, channels)
    """
    Ahat = A_node @ V  # V^T @ a = (a^T @ V)^T, but batched as A @ V
    return Ahat
