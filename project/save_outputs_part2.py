"""
save_outputs_part2.py
Persist all Part II intermediate objects for Part III.
"""

import os
import json
import numpy as np
from scipy import sparse
import config_part2 as cfg


def save_sparse_matrix(path, M):
    """Save a scipy sparse matrix as .npz."""
    sparse.save_npz(path, M.tocsr())


def save_subject_part2(subject_id, data):
    """
    Save all Part II outputs for one subject.

    Parameters
    ----------
    subject_id : int
    data : dict mapping filename (str) to value
        numpy arrays  -> .npy
        sparse mats   -> .npz  (key ends with '.npz')
        lists/dicts   -> .json (key ends with '.json')
    """
    out_dir = os.path.join(cfg.processed_dir, f"subject_{subject_id}")
    os.makedirs(out_dir, exist_ok=True)

    for key, value in data.items():
        path = os.path.join(out_dir, key)
        if isinstance(value, np.ndarray):
            np.save(path if path.endswith('.npy') else path + '.npy', value)
        elif sparse.issparse(value):
            save_sparse_matrix(path if path.endswith('.npz') else path + '.npz', value)
        elif isinstance(value, (dict, list)):
            with open(path if path.endswith('.json') else path + '.json', 'w') as f:
                json.dump(value, f, indent=2, default=_json_default)
        else:
            print(f"  [WARN] Skipping unknown type for key={key}: {type(value)}")


def _json_default(obj):
    """JSON serialiser for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
