"""
part3_feature_recompute.py
Recompute every feature family from (potentially noisy) EEG / node features.
All functions are stateless — they use the graph / Hodge basis from Part II
(trained on clean data) and only transform the input.
"""
import numpy as np
from scipy.signal import hilbert
from preprocess import apply_bandpass
import config as cfg1            # Part I config (fs, filter_bank, broad_band)
import config_part3 as cfg3
#  Node bandpower

def recompute_node_bp(X_std_noisy, eps=1e-8):
    """
    From standardised EEG → filter-bank → log-bandpower → flat features.

    X_std_noisy : (trials, channels, samples)

    Returns
    -------
    A_fb : (trials, bands, channels)   node BP array
    F_fb : (trials, bands*channels)    flattened
    X_fb : (trials, bands, channels, samples)  filtered EEG (for phase flow)
    """
    bands = cfg1.filter_bank
    fb_list = []
    for low, high in bands:
        fb_list.append(apply_bandpass(X_std_noisy, low, high, cfg1.fs))
    X_fb = np.stack(fb_list, axis=1)          # (trials, bands, ch, samples)
    power = np.mean(X_fb ** 2, axis=-1)       # (trials, bands, ch)
    A_fb = np.log(power + eps)
    F_fb = A_fb.reshape(A_fb.shape[0], -1)
    return A_fb, F_fb, X_fb
#  Graph spectral

def recompute_graph_spectral(A_fb, V):
    """
    A_fb : (trials, bands, channels)
    V    : (channels, channels) graph eigenvectors
    """
    Ahat = A_fb @ V
    return Ahat.reshape(Ahat.shape[0], -1)
#  Gradient edge-flow

def recompute_gradient_edge(A_fb, edges):
    """
    A_fb  : (trials, bands, channels)
    edges : list of (i, j)
    """
    n_tr, n_b, _ = A_fb.shape
    n_e = len(edges)
    Y = np.zeros((n_tr, n_b, n_e))
    for idx, (i, j) in enumerate(edges):
        Y[:, :, idx] = A_fb[:, :, i] - A_fb[:, :, j]
    return Y.reshape(n_tr, -1)
#  Phase-lag edge-flow

def recompute_phase_edge(X_fb, edges):
    """
    X_fb  : (trials, bands, channels, samples)
    edges : list of (i, j)
    """
    n_tr, n_b, n_ch, n_s = X_fb.shape
    n_e = len(edges)
    Y = np.zeros((n_tr, n_b, n_e))
    for b in range(n_b):
        analytic = hilbert(X_fb[:, b, :, :], axis=-1)
        phi = np.angle(analytic)
        for idx, (i, j) in enumerate(edges):
            delta = phi[:, j, :] - phi[:, i, :]
            Y[:, b, idx] = np.mean(np.sin(delta), axis=-1)
    return Y   # (trials, bands, n_edges)  — keep 3-D for Hodge transform
#  Hodge spectral (phase)

def recompute_hodge_spectral(Y_phase, U):
    """
    Y_phase : (trials, bands, n_edges)
    U       : (n_edges, n_edges) Hodge eigenvectors
    """
    Yhat = Y_phase @ U      # (trials, bands, n_edges)
    return Yhat


def truncate_hodge(Yhat, k):
    """Keep first k coefficients per band, flatten."""
    return Yhat[:, :, :k].reshape(Yhat.shape[0], -1)
#  Hodge energy (phase)

def recompute_hodge_energy(Y_phase, Q_exact, Q_coexact, Q_harm, eps=1e-8):
    """
    Returns (trials, bands*6) flat energy features.
    """
    n_tr, n_b, n_e = Y_phase.shape
    out = np.zeros((n_tr, n_b, 6))
    for r in range(n_tr):
        for b in range(n_b):
            y = Y_phase[r, b, :]
            ye = Q_exact @ (Q_exact.T @ y) if Q_exact.shape[1] else np.zeros_like(y)
            yc = Q_coexact @ (Q_coexact.T @ y) if Q_coexact.shape[1] else np.zeros_like(y)
            yh = Q_harm @ (Q_harm.T @ y) if Q_harm.shape[1] else np.zeros_like(y)
            Ee, Ec, Eh = np.sum(ye**2), np.sum(yc**2), np.sum(yh**2)
            Et = np.sum(y**2) + eps
            out[r, b] = [Ee, Ec, Eh, Ee/Et, Ec/Et, Eh/Et]
    return out.reshape(n_tr, -1)
