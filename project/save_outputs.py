import numpy as np
import os
import json

def save_subject_data(subject_id, data_dict):
    """
    Saves processed feature arrays and metadata for Part II.
    
    Parameters:
    subject_id : int
    data_dict  : dict containing arrays to save
    """
    subject_dir = f"processed/subject_{subject_id}"
    os.makedirs(subject_dir, exist_ok=True)
    
    for key, value in data_dict.items():
        if isinstance(value, np.ndarray):
            # Save numpy arrays
            np.save(os.path.join(subject_dir, f"{key}.npy"), value)
        elif isinstance(value, dict) and key.endswith('npz'):
            # Save multiple numpy arrays in an npz archive (e.g. scalers or standardization params)
            np.savez(os.path.join(subject_dir, f"{key}"), **value)
        elif isinstance(value, list) and key == "channel_names":
            # Save channel names as json
            with open(os.path.join(subject_dir, f"{key}.json"), 'w') as f:
                json.dump(value, f)
        else:
            print(f"Warning: skipping unknown data type for key {key}")
