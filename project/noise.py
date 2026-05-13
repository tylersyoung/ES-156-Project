import numpy as np

def add_awgn(X, snr_db, random_state=None):
    """
    Adds Additive White Gaussian Noise (AWGN) to the signal at a specific SNR level.
    
    Parameters:
    X            : array of shape (trials, channels, samples)
    snr_db       : target Signal-to-Noise Ratio in dB
    random_state : int or np.random.RandomState instance for reproducibility
    
    Returns:
    X_noisy      : array of the same shape with added noise
    """
    rng = np.random.default_rng(random_state)
    
    # Compute signal power: mean(X^2)
    # Computed globally over all dimensions to maintain relative channel variances
    signal_power = np.mean(X**2)
    
    # Compute noise power from SNR definition: SNR_dB = 10 * log10(P_signal / P_noise)
    # => P_noise = P_signal / (10^(SNR_dB / 10))
    noise_power = signal_power / (10**(snr_db / 10))
    
    # Generate Gaussian noise with mean 0 and variance = noise_power
    noise = rng.normal(loc=0.0, scale=np.sqrt(noise_power), size=X.shape)
    
    return X + noise
