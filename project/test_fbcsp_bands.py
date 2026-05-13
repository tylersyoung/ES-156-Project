"""
Test FBCSP: 9 bands with varying top_k and n_components.
"""
import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)

from data_loader import load_subject_data
from preprocess import standardize_channels, apply_car, apply_bandpass
from classifiers import train_evaluate_csp_lda, train_evaluate_fbcsp_lda
import config

bands_9 = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24),
           (24, 28), (28, 32), (32, 36), (36, 40)]

# CSP baseline
csp_accs = {}
for subj in range(1, 10):
    X_train_win, y_train, X_test_win, y_test, ch = load_subject_data(subj)
    if config.use_car:
        X_train_win = apply_car(X_train_win)
        X_test_win = apply_car(X_test_win)
    X_train_std, X_test_std, _, _ = standardize_channels(X_train_win, X_test_win)
    X_train_broad = apply_bandpass(X_train_std, 8, 30, config.fs)
    X_test_broad = apply_bandpass(X_test_std, 8, 30, config.fs)
    m, _, _ = train_evaluate_csp_lda(X_train_broad, y_train, X_test_broad, y_test)
    csp_accs[subj] = m['accuracy']
print(f"CSP+LDA mean = {np.mean(list(csp_accs.values())):.3f}\n")

configs = [
    (4, 12), (4, 18), (4, 24), (4, 36),  # 9*4=36 feat, varying top_k
    (2, 8),  (2, 12), (2, 18),            # 9*2=18 feat, varying top_k
]

for n_comp, top_k in configs:
    total = 9 * n_comp
    label = f"9 bands, {n_comp} comp, top_k={top_k} ({total} total)"
    deltas = []
    for subj in range(1, 10):
        X_train_win, y_train, X_test_win, y_test, ch = load_subject_data(subj)
        if config.use_car:
            X_train_win = apply_car(X_train_win)
            X_test_win = apply_car(X_test_win)
        X_train_std, X_test_std, _, _ = standardize_channels(X_train_win, X_test_win)
        X_fb_tr = np.stack([apply_bandpass(X_train_std, l, h, config.fs) for l, h in bands_9], axis=1)
        X_fb_te = np.stack([apply_bandpass(X_test_std, l, h, config.fs) for l, h in bands_9], axis=1)
        m, _, _, _ = train_evaluate_fbcsp_lda(X_fb_tr, y_train, X_fb_te, y_test,
                                               n_components=n_comp, top_k=top_k)
        deltas.append(m['accuracy'] - csp_accs[subj])
    
    mean_d = np.mean(deltas)
    wins = sum(1 for d in deltas if d >= 0)
    mean_fb = np.mean(list(csp_accs.values())) + mean_d
    print(f"{label}: FBCSP={mean_fb:.3f}  Δ={'+' if mean_d>=0 else ''}{mean_d:.3f}  wins={wins}/9")
