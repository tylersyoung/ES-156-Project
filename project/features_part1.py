import numpy as np
from scipy.signal import welch

def compute_psd_trials(X, fs, window="hann", nperseg=250, noverlap=125):
    """
    Computes Welch Power Spectral Density for each trial and channel.
    
    Parameters:
    X       : array of shape (trials, channels, samples)
    fs      : Sampling rate
    
    Returns:
    freqs   : array of frequencies
    psd     : array of shape (trials, channels, frequencies)
    """
    freqs, psd = welch(X, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, axis=-1)
    return freqs, psd

def compute_class_average_psd(psd, y):
    """
    Computes class-average PSD.
    
    Parameters:
    psd     : array of shape (trials, channels, frequencies)
    y       : labels of shape (trials,)
    
    Returns:
    class_avg_psd : array of shape (classes, channels, frequencies)
    """
    classes = np.unique(y)
    class_avg_psd = []
    
    for c in classes:
        # Average over trials for class c
        avg_psd = np.mean(psd[y == c], axis=0)
        class_avg_psd.append(avg_psd)
        
    return np.array(class_avg_psd)

def extract_log_bandpower(X, eps=1e-8):
    """
    Extracts log-bandpower features for broad-band filtered data.
    a_{r,i} = log( mean_n( X[r, i, n]^2 ) + eps )
    
    Parameters:
    X       : array of shape (trials, channels, samples)
    
    Returns:
    F       : array of shape (trials, channels)
    """
    # mean over time axis (axis=-1)
    power = np.mean(X**2, axis=-1)
    F = np.log(power + eps)
    return F

def extract_filterbank_log_bandpower(X_fb, eps=1e-8):
    """
    Extracts log-bandpower features for filter-bank data.
    a_{r,b,i} = log( mean_n( X_fb[r, b, i, n]^2 ) + eps )
    
    Parameters:
    X_fb    : array of shape (trials, bands, channels, samples)
    
    Returns:
    A_fb    : array of shape (trials, bands, channels)  - Node-level features for Part II
    F_fb    : array of shape (trials, bands * channels) - Flattened features for Part I classifiers
    """
    # mean over time axis (axis=-1)
    power = np.mean(X_fb**2, axis=-1)
    A_fb = np.log(power + eps)
    
    # Flatten across bands and channels for classical classifiers
    trials, bands, channels = A_fb.shape
    F_fb = A_fb.reshape(trials, bands * channels)
    
    return A_fb, F_fb
