"""
part3_loaders.py
Load Part I and Part II saved features/matrices for a given subject.
"""
import os, json
import numpy as np
from scipy import sparse


def load_subject(subject_id):
    """Return a flat dict with every array / matrix Part III needs."""
    d1 = f"processed/subject_{subject_id}"
    d2 = f"processed_part2/subject_{subject_id}"
    out = {}
    for name in [
        "X_train_std", "X_test_std",
        "X_train_filterbank", "X_test_filterbank",
        "A_train_filterbank", "A_test_filterbank",
        "F_train_filterbank", "F_test_filterbank",
        "y_train", "y_test",
    ]:
        out[name] = np.load(os.path.join(d1, f"{name}.npy"))
    with open(os.path.join(d1, "channel_names.json")) as f:
        out["channel_names"] = json.load(f)
    for name in [
        "adjacency_sparse",
        "hodge_eigenvalues", "hodge_eigenvectors",
        "graph_eigenvalues", "graph_eigenvectors",
        "F_train_edge_grad", "F_test_edge_grad",
        "F_train_edge_sinphase", "F_test_edge_sinphase",
        "F_train_edge_dwpli", "F_test_edge_dwpli",
        "F_train_graph_full", "F_test_graph_full",
        "F_train_hodge_dwpli_full", "F_test_hodge_dwpli_full",
        "F_train_hodge_dwpli_energy", "F_test_hodge_dwpli_energy",
        "Y_train_sinphase_edgeflows", "Y_test_sinphase_edgeflows",
        "Y_train_dwpli_edgeflows", "Y_test_dwpli_edgeflows",
        "Y_train_phase_edgeflows", "Y_test_phase_edgeflows",
        "Yhat_phase_train", "Yhat_phase_test",
    ]:
        out[name] = np.load(os.path.join(d2, f"{name}.npy"))

    # sparse matrices
    out["B1"] = sparse.load_npz(os.path.join(d2, "B1.npz"))
    out["B2"] = sparse.load_npz(os.path.join(d2, "B2.npz"))
    out["L1"] = sparse.load_npz(os.path.join(d2, "L1.npz"))

    with open(os.path.join(d2, "edges.json")) as f:
        out["edges"] = [tuple(e) for e in json.load(f)]
    with open(os.path.join(d2, "triangles.json")) as f:
        out["triangles"] = [tuple(t) for t in json.load(f)]
    with open(os.path.join(d2, "part2_metadata.json")) as f:
        out["part2_meta"] = json.load(f)

    return out
