import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
import config

def load_subject_data(subject_id):
    """
    Loads BNCI 2014-001 (BCIC IV-2a) data for a given subject.
    Returns subject-wise train and test trials, labels, and channel names.
    Extracts the defined trial window (default 2.5s to 5.5s) and keeps only EEG channels.
    """
    dataset = BNCI2014_001()
    
    # Define the 22 EEG channels for this dataset
    eeg_channels = [
        'Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 
        'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 
        'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 
        'P1', 'Pz', 'P2', 'POz'
    ]
    
    # Use MOABB Paradigm to handle epoching, window extraction, and event filtering
    tmin, tmax = config.trial_window
    paradigm = MotorImagery(
        n_classes=2, 
        events=config.selected_classes, 
        tmin=tmin, 
        tmax=tmax, 
        baseline=None, 
        channels=eeg_channels
    )
    
    X, labels, metadata = paradigm.get_data(dataset=dataset, subjects=[subject_id])
    
    # Map labels: left_hand -> 0, right_hand -> 1
    label_map = {config.selected_classes[0]: 0, config.selected_classes[1]: 1}
    y = np.array([label_map[lbl] for lbl in labels])
    
    # Enforce exactly L = (tmax - tmin) * fs samples
    # MNE includes the exact tmax boundary point which gives +1 sample sometimes
    L_expected = int((tmax - tmin) * config.fs)
    X = X[:, :, :L_expected]
    
    # Split into train and test based on the session metadata
    # '0train' -> training session, '1test' -> evaluation session
    train_mask = metadata['session'] == '0train'
    test_mask = metadata['session'] == '1test'
    
    X_train_win = X[train_mask]
    y_train = y[train_mask]
    
    X_test_win = X[test_mask]
    y_test = y[test_mask]
    
    channel_names = eeg_channels
    
    return X_train_win, y_train, X_test_win, y_test, channel_names

if __name__ == "__main__":
    # Test loader
    X_tr, y_tr, X_te, y_te, ch_names = load_subject_data(1)
    print(f"X_train shape: {X_tr.shape}")
    print(f"y_train shape: {y_tr.shape}")
    print(f"X_test shape: {X_te.shape}")
    print(f"Channels: {len(ch_names)}")
