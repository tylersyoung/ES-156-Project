"""
edge_flows.py
Convert node-level log-bandpower features to oriented edge-flow features.

Provides three edge-flow definitions:
  1. Gradient edge-flow:  y_e = a_i - a_j  (lives entirely in im(B1^T), exact subspace)
  2. Phase-lag edge-flow (sin):  y_e = mean_n sin(phi_j[n] - phi_i[n])  (Hilbert-based)
  3. Phase-lag edge-flow (dWPLI): debiased Weighted Phase-Lag Index from cross-spectrum
"""

import numpy as np
from scipy.signal import hilbert, csd
import config as cfg_part1


def node_to_edge_flows(A, edges):
    """
    Lift node features to edge-flow features.
    For edge e = (i -> j):  y_e = a_i - a_j

    Parameters
    ----------
    A : ndarray, shape (trials, bands, channels)
        Node-level log-bandpower features.
    edges : list of (int, int)
        Oriented edges (i -> j), i < j.

    Returns
    -------
    Y : ndarray, shape (trials, bands, n_edges)
        Edge-flow features.
    """
    n_trials, n_bands, _ = A.shape
    n_edges = len(edges)

    Y = np.zeros((n_trials, n_bands, n_edges))

    for e_idx, (i, j) in enumerate(edges):
        # y_e = a_i - a_j  (gradient along the oriented edge)
        Y[:, :, e_idx] = A[:, :, i] - A[:, :, j]

    return Y


def node_to_edge_flows_broad(A_broad, edges):
    """
    Lift broad-band node features to edge-flow features.
    For edge e = (i -> j):  y_e = a_i - a_j

    Parameters
    ----------
    A_broad : ndarray, shape (trials, channels)
    edges : list of (int, int)

    Returns
    -------
    Y : ndarray, shape (trials, n_edges)
    """
    n_trials, _ = A_broad.shape
    n_edges = len(edges)

    Y = np.zeros((n_trials, n_edges))

    for e_idx, (i, j) in enumerate(edges):
        Y[:, e_idx] = A_broad[:, i] - A_broad[:, j]

    return Y


def compute_sinphase_edge_flows(X_fb, edges):
    """
    Compute sin-of-phase-difference edge-flow features from filtered EEG.
    (Original method — kept as secondary comparison.)

    For each trial r, band b, edge e = (i -> j):
        1. Compute analytic signal via Hilbert transform.
        2. Extract instantaneous phase phi[r, b, ch, n].
        3. y_phase[r, b, e] = mean_n sin(phi[r,b,j,n] - phi[r,b,i,n])

    This is a genuinely non-gradient edge signal — it does NOT
    equal B1^T @ (some node signal), so its Hodge decomposition
    can have nonzero coexact and harmonic components.

    Parameters
    ----------
    X_fb : ndarray, shape (trials, bands, channels, samples)
        Band-pass filtered EEG from Part I.
    edges : list of (int, int)
        Oriented edges (i -> j), i < j.

    Returns
    -------
    Y_phase : ndarray, shape (trials, bands, n_edges)
    """
    n_trials, n_bands, n_channels, n_samples = X_fb.shape
    n_edges = len(edges)

    Y_phase = np.zeros((n_trials, n_bands, n_edges))

    for b in range(n_bands):
        # Hilbert along time axis for all trials/channels at once
        # hilbert expects real input; returns complex analytic signal
        analytic = hilbert(X_fb[:, b, :, :], axis=-1)  # (trials, channels, samples)
        phi = np.angle(analytic)  # instantaneous phase

        for e_idx, (i, j) in enumerate(edges):
            # Phase difference: phi_j - phi_i
            delta_phi = phi[:, j, :] - phi[:, i, :]  # (trials, samples)
            # Mean sin of phase difference
            Y_phase[:, b, e_idx] = np.mean(np.sin(delta_phi), axis=-1)

    return Y_phase


def compute_dwpli_edge_flows(X_fb, edges, fs=None, filter_bank=None):
    """
    Compute debiased Weighted Phase-Lag Index (dWPLI) edge-flow features.

    For each trial r, band b, edge e = (i -> j):
        1. Compute cross-spectrum S_ij(f) via Welch's method
        2. Extract Im{S_ij(f)} for frequencies within band b
        3. Compute dWPLI = (n*<Im{S}>^2 - <Im{S}^2>) / (n*<|Im{S}|>^2 - <Im{S}^2>)
        4. Apply sign: y_e = sign(mean(Im{S})) * dWPLI  (preserves i->j orientation)

    dWPLI is robust to volume conduction (rejects zero-lag components) and
    corrects for finite-sample bias.

    Parameters
    ----------
    X_fb : ndarray, shape (trials, bands, channels, samples)
        Band-pass filtered EEG from Part I.
    edges : list of (int, int)
        Oriented edges (i -> j), i < j.
    fs : float or None
        Sampling rate. If None, uses config.fs.
    filter_bank : list of (float, float) or None
        Frequency band boundaries. If None, uses config.filter_bank.

    Returns
    -------
    Y_dwpli : ndarray, shape (trials, bands, n_edges)
        dWPLI edge-flow features, values in [-1, 1].
    """
    if fs is None:
        fs = cfg_part1.fs
    if filter_bank is None:
        filter_bank = cfg_part1.filter_bank

    n_trials, n_bands, n_channels, n_samples = X_fb.shape
    n_edges = len(edges)

    # Welch CSD parameters — use short segments for frequency resolution
    # with enough overlap for stable estimates
    nperseg = min(n_samples, 128)
    noverlap = nperseg // 2

    Y_dwpli = np.zeros((n_trials, n_bands, n_edges))

    for b in range(n_bands):
        low_hz, high_hz = filter_bank[b]

        for e_idx, (i, j) in enumerate(edges):
            # Compute cross-spectral density via Welch (vectorized over trials)
            # X_fb[:, b, i, :] has shape (trials, samples)
            freqs, Sij = csd(
                X_fb[:, b, i, :], X_fb[:, b, j, :],
                fs=fs, nperseg=nperseg, noverlap=noverlap,
                return_onesided=True, axis=-1
            )
            # Sij has shape (trials, freqs)

            # Select frequencies within this band
            band_mask = (freqs >= low_hz) & (freqs <= high_hz)
            if not np.any(band_mask):
                band_mask = np.ones(len(freqs), dtype=bool)

            # Imaginary parts of cross-spectrum within band
            im_S = np.imag(Sij[:, band_mask])  # (trials, n_freqs)
            n_freqs = im_S.shape[1]

            if n_freqs < 2:
                Y_dwpli[:, b, e_idx] = 0.0
                continue

            # dWPLI computation (vectorized over trials)
            # Numerator: n * <Im{S}>^2 - <Im{S}^2>
            mean_im = np.mean(im_S, axis=1)  # (trials,)
            mean_im_sq = np.mean(im_S ** 2, axis=1)  # (trials,)
            numerator = n_freqs * mean_im ** 2 - mean_im_sq

            # Denominator: n * <|Im{S}|>^2 - <Im{S}^2>
            mean_abs_im_sq = np.mean(np.abs(im_S), axis=1) ** 2  # (trials,)
            denominator = n_freqs * mean_abs_im_sq - mean_im_sq

            # Avoid division by zero
            valid = np.abs(denominator) > 1e-30
            
            dwpli_val = np.zeros(n_trials)
            dwpli_val[valid] = numerator[valid] / denominator[valid]
            
            # Clamp to [0, 1]
            dwpli_val = np.clip(dwpli_val, 0.0, 1.0)
            
            # Apply sign from mean imaginary part
            Y_dwpli[:, b, e_idx] = np.sign(mean_im) * dwpli_val

    return Y_dwpli


def compute_phase_edge_flows(X_fb, edges, method='dwpli', **kwargs):
    """
    Wrapper that dispatches to the appropriate phase-lag estimator.

    Parameters
    ----------
    X_fb : ndarray, shape (trials, bands, channels, samples)
    edges : list of (int, int)
    method : str, one of 'dwpli' or 'sin'

    Returns
    -------
    Y_phase : ndarray, shape (trials, bands, n_edges)
    """
    if method == 'dwpli':
        return compute_dwpli_edge_flows(X_fb, edges, **kwargs)
    elif method == 'sin':
        return compute_sinphase_edge_flows(X_fb, edges)
    else:
        raise ValueError(f"Unknown phase-flow method: {method}")
