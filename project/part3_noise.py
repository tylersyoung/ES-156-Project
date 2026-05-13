"""
part3_noise.py
AWGN injection with reproducible seeds and empirical SNR validation.
"""
import numpy as np


def add_awgn(X, snr_db, rng):
    """
    Add AWGN at a target SNR (dB).

    Parameters
    ----------
    X : ndarray  (any shape)
    snr_db : float
    rng : np.random.Generator

    Returns
    -------
    X_noisy, empirical_snr_db
    """
    signal_power = np.mean(X ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=X.shape)
    empirical_snr = 10 * np.log10(signal_power / np.mean(noise ** 2))
    return X + noise, float(empirical_snr)


def make_seed(base, subject, snr_idx, rep):
    return base + 1000 * subject + 100 * snr_idx + rep
