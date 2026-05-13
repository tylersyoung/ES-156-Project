"""
boundary_matrices.py
Build oriented boundary matrices B1, B2 and verify the chain condition B1 @ B2 = 0.
"""

import numpy as np
from scipy import sparse


def build_B1(n_nodes, edges):
    """
    Build the node-to-edge boundary operator B1.

    B1 has shape (n_nodes, n_edges).
    For edge e = (i -> j) with i < j:
        B1[i, e] = -1
        B1[j, e] = +1

    Parameters
    ----------
    n_nodes : int
    edges : list of (int, int), oriented i < j

    Returns
    -------
    B1 : scipy.sparse.csr_matrix, shape (n_nodes, n_edges)
    """
    n_edges = len(edges)
    rows, cols, vals = [], [], []

    for e_idx, (i, j) in enumerate(edges):
        rows.append(i)
        cols.append(e_idx)
        vals.append(-1.0)

        rows.append(j)
        cols.append(e_idx)
        vals.append(+1.0)

    B1 = sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(n_nodes, n_edges)
    )
    return B1


def build_B2(edges, triangles):
    """
    Build the edge-to-triangle boundary operator B2.

    B2 has shape (n_edges, n_triangles).
    For triangle t = (i, j, k) with i < j < k:
        ∂[i,j,k] = [j,k] - [i,k] + [i,j]
    So:
        B2[edge_index(j,k), t] = +1
        B2[edge_index(i,k), t] = -1
        B2[edge_index(i,j), t] = +1

    Parameters
    ----------
    edges : list of (int, int)
    triangles : list of (int, int, int)

    Returns
    -------
    B2 : scipy.sparse.csr_matrix, shape (n_edges, n_triangles)
    """
    n_edges = len(edges)
    n_triangles = len(triangles)

    # Build edge-to-index lookup
    edge_index = {e: idx for idx, e in enumerate(edges)}

    rows, cols, vals = [], [], []

    for t_idx, (i, j, k) in enumerate(triangles):
        # [i,j]
        e_ij = edge_index[(i, j)]
        rows.append(e_ij)
        cols.append(t_idx)
        vals.append(+1.0)

        # [i,k]
        e_ik = edge_index[(i, k)]
        rows.append(e_ik)
        cols.append(t_idx)
        vals.append(-1.0)

        # [j,k]
        e_jk = edge_index[(j, k)]
        rows.append(e_jk)
        cols.append(t_idx)
        vals.append(+1.0)

    B2 = sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(n_edges, n_triangles)
    )
    return B2


def verify_chain_condition(B1, B2):
    """
    Verify B1 @ B2 = 0 (the fundamental chain condition).

    Returns
    -------
    max_abs : float
        Maximum absolute value of B1 @ B2. Should be < 1e-10.
    passed : bool
    """
    C = B1 @ B2
    if C.nnz > 0:
        max_abs = float(np.max(np.abs(C.data)))
    else:
        max_abs = 0.0

    passed = max_abs < 1e-10
    return max_abs, passed
