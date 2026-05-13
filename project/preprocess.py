import numpy as np
from scipy import signal

def standardize_channels(X_train_win, X_test_win, eps=1e-8):
    """
    Computes channel-wise mean and standard deviation from training data only.
    Standardizes both training and test sets.
    
    Parameters:
    X_train_win : array of shape (trials, channels, samples)
    X_test_win  : array of shape (trials, channels, samples)
    eps         : small constant to avoid division by zero
    
    Returns:
    X_train_std, X_test_std, mu, sigma
    """
    # mu shape: (channels,)
    # sigma shape: (channels,)
    # Compute over both trials and samples
    mu = np.mean(X_train_win, axis=(0, 2))
    sigma = np.std(X_train_win, axis=(0, 2))
    
    # Reshape for broadcasting: (1, channels, 1)
    mu_bc = mu[np.newaxis, :, np.newaxis]
    sigma_bc = sigma[np.newaxis, :, np.newaxis]
    
    X_train_std = (X_train_win - mu_bc) / (sigma_bc + eps)
    X_test_std = (X_test_win - mu_bc) / (sigma_bc + eps)
    
    return X_train_std, X_test_std, mu, sigma

def apply_car(X):
    """
    Common Average Reference: subtracts the mean across all channels
    at each time point.
    
    Parameters:
    X : array of shape (trials, channels, samples)
    
    Returns:
    X_car : array of the same shape
    """
    return X - np.mean(X, axis=1, keepdims=True)

def design_bandpass(low_hz, high_hz, fs, order=4):
    """
    Designs a Butterworth bandpass filter.
    
    Returns:
    b, a : ndarray, ndarray (Numerator and denominator polynomials of the IIR filter)
    """
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass(X, low_hz, high_hz, fs, order=4):
    """
    Applies zero-phase Butterworth bandpass filter using filtfilt.
    Filtering is done along the time axis (axis=-1).
    
    Parameters:
    X       : array of shape (trials, channels, samples)
    low_hz  : Lower cutoff frequency
    high_hz : Upper cutoff frequency
    fs      : Sampling rate
    order   : Filter order
    
    Returns:
    X_filt  : filtered array of the same shape
    """
    b, a = design_bandpass(low_hz, high_hz, fs, order=order)
    # Apply filter along the last axis (time samples)
    X_filt = signal.filtfilt(b, a, X, axis=-1)
    return X_filt

def compute_filter_response(low_hz, high_hz, fs, order=4, worN=2000):
    """
    Computes the frequency response of the bandpass filter for plotting.
    
    Returns:
    w : frequencies in Hz
    h : frequency response
    """
    b, a = design_bandpass(low_hz, high_hz, fs, order=order)
    w, h = signal.freqz(b, a, worN=worN, fs=fs)
    return w, h
