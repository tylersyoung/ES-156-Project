import numpy as np
import pandas as pd
from preprocess import apply_bandpass
from features_part1 import extract_log_bandpower, extract_filterbank_log_bandpower
from classifiers import (scale_features, train_evaluate_svm, train_evaluate_lda,
                          train_evaluate_csp_lda, train_evaluate_fbcsp_lda)
from noise import add_awgn
import config

def run_clean_evaluation(X_train_std, y_train, X_test_std, y_test, subject_id, data_to_save):
    """
    Runs baseline feature extraction and classification on clean data.
    """
    results = []
    
    # 1. Broad-band filtering
    X_train_broad = apply_bandpass(X_train_std, config.broad_band[0], config.broad_band[1], config.fs)
    X_test_broad = apply_bandpass(X_test_std, config.broad_band[0], config.broad_band[1], config.fs)
    
    data_to_save['X_train_broad'] = X_train_broad
    data_to_save['X_test_broad'] = X_test_broad
    
    # Broad-band Features
    A_train_broad = extract_log_bandpower(X_train_broad)
    A_test_broad = extract_log_bandpower(X_test_broad)
    
    data_to_save['A_train_broad'] = A_train_broad
    data_to_save['A_test_broad'] = A_test_broad
    data_to_save['F_train_broad'] = A_train_broad  # already flattened
    data_to_save['F_test_broad'] = A_test_broad
    
    # 2. Filter-bank filtering
    X_train_fb = []
    X_test_fb = []
    for low, high in config.filter_bank:
        X_train_fb.append(apply_bandpass(X_train_std, low, high, config.fs))
        X_test_fb.append(apply_bandpass(X_test_std, low, high, config.fs))
        
    X_train_fb = np.stack(X_train_fb, axis=1) # shape: (trials, bands, channels, samples)
    X_test_fb = np.stack(X_test_fb, axis=1)
    
    data_to_save['X_train_filterbank'] = X_train_fb
    data_to_save['X_test_filterbank'] = X_test_fb
    
    # Filter-bank Features
    A_train_fb, F_train_fb = extract_filterbank_log_bandpower(X_train_fb)
    A_test_fb, F_test_fb = extract_filterbank_log_bandpower(X_test_fb)
    
    data_to_save['A_train_filterbank'] = A_train_fb
    data_to_save['A_test_filterbank'] = A_test_fb
    data_to_save['F_train_filterbank'] = F_train_fb
    data_to_save['F_test_filterbank'] = F_test_fb
    
    # Scale Features
    F_train_broad_scaled, F_test_broad_scaled, scaler_broad = scale_features(A_train_broad, A_test_broad)
    F_train_fb_scaled, F_test_fb_scaled, scaler_fb = scale_features(F_train_fb, F_test_fb)
    
    data_to_save['feature_scaler_broad.npz'] = {'mean': scaler_broad.mean_, 'scale': scaler_broad.scale_}
    data_to_save['feature_scaler_filterbank.npz'] = {'mean': scaler_fb.mean_, 'scale': scaler_fb.scale_}
    
    # Classification - SVM
    metrics, clf = train_evaluate_svm(F_train_broad_scaled, y_train, F_test_broad_scaled, y_test)
    results.append({'subject': subject_id, 'method': 'Broad-band BP + SVM', **metrics})
    
    metrics, clf = train_evaluate_svm(F_train_fb_scaled, y_train, F_test_fb_scaled, y_test)
    results.append({'subject': subject_id, 'method': 'Filter-bank BP + SVM', **metrics})
    
    # Classification - LDA
    metrics, clf = train_evaluate_lda(F_train_broad_scaled, y_train, F_test_broad_scaled, y_test)
    results.append({'subject': subject_id, 'method': 'Broad-band BP + LDA', **metrics})
    
    metrics, clf = train_evaluate_lda(F_train_fb_scaled, y_train, F_test_fb_scaled, y_test)
    results.append({'subject': subject_id, 'method': 'Filter-bank BP + LDA', **metrics})
    
    # Classification - CSP + LDA (broadband)
    metrics, csp, lda = train_evaluate_csp_lda(X_train_broad, y_train, X_test_broad, y_test)
    results.append({'subject': subject_id, 'method': 'CSP + LDA', **metrics})
    
    # Classification - FBCSP + LDA (true per-band CSP with MI feature selection)
    metrics, csps, selector, lda = train_evaluate_fbcsp_lda(
        X_train_fb, y_train, X_test_fb, y_test
    )
    results.append({'subject': subject_id, 'method': 'FBCSP + LDA', **metrics})
    
    return results, data_to_save

def run_noise_evaluation(X_train_std, y_train, X_test_std, y_test, subject_id, repetitions=5):
    """
    Evaluates baseline methods under varying levels of AWGN.
    Trains on clean training data, evaluates on noisy test data.
    Now includes CSP+LDA and FBCSP+LDA noise sensitivity.
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    
    results = []
    
    # Broad-band path
    X_train_broad = apply_bandpass(X_train_std, config.broad_band[0], config.broad_band[1], config.fs)
    A_train_broad = extract_log_bandpower(X_train_broad)
    F_train_broad_scaled, _, scaler_broad = scale_features(A_train_broad, A_train_broad)
    
    # Filter-bank path
    X_train_fb = np.stack([apply_bandpass(X_train_std, l, h, config.fs) for l, h in config.filter_bank], axis=1)
    _, F_train_fb = extract_filterbank_log_bandpower(X_train_fb)
    F_train_fb_scaled, _, scaler_fb = scale_features(F_train_fb, F_train_fb)
    
    # Train SVM classifiers (existing)
    _, svm_broad = train_evaluate_svm(F_train_broad_scaled, y_train, F_train_broad_scaled, y_train)
    _, svm_fb = train_evaluate_svm(F_train_fb_scaled, y_train, F_train_fb_scaled, y_train)
    
    # Train CSP + LDA on clean broadband
    csp_obj = CSP(n_components=config.n_csp_components, reg='ledoit_wolf', log=True, norm_trace=False)
    F_train_csp = csp_obj.fit_transform(X_train_broad, y_train)
    lda_csp = LinearDiscriminantAnalysis()
    lda_csp.fit(F_train_csp, y_train)
    
    # Train FBCSP + LDA on clean filter-bank
    n_bands = X_train_fb.shape[1]
    fbcsp_csps = []
    F_train_fbcsp_parts = []
    for b in range(n_bands):
        n_comp = min(config.n_csp_components, X_train_fb.shape[2])
        csp_b = CSP(n_components=n_comp, reg='ledoit_wolf', log=True, norm_trace=False)
        F_b = csp_b.fit_transform(X_train_fb[:, b, :, :], y_train)
        fbcsp_csps.append(csp_b)
        F_train_fbcsp_parts.append(F_b)
    F_train_fbcsp_all = np.concatenate(F_train_fbcsp_parts, axis=1)
    
    actual_k = min(config.fbcsp_top_k, F_train_fbcsp_all.shape[1])
    if actual_k >= F_train_fbcsp_all.shape[1]:
        F_train_fbcsp_sel = F_train_fbcsp_all
        fbcsp_selector = None
    else:
        from functools import partial
        mi_scorer = partial(mutual_info_classif, random_state=config.random_seed)
        fbcsp_selector = SelectKBest(score_func=mi_scorer, k=actual_k)
        F_train_fbcsp_sel = fbcsp_selector.fit_transform(F_train_fbcsp_all, y_train)
    lda_fbcsp = LinearDiscriminantAnalysis()
    lda_fbcsp.fit(F_train_fbcsp_sel, y_train)
    for snr in config.snr_levels:
        for rep in range(repetitions):
            # Seed per rep/snr/subject for reproducibility across runs
            seed = config.random_seed + subject_id*1000 + snr*10 + rep
            
            # 1. Add Noise
            X_test_noisy_std = add_awgn(X_test_std, snr_db=snr, random_state=seed)
            
            # 2. Filter Noisy Test Data
            X_test_broad = apply_bandpass(X_test_noisy_std, config.broad_band[0], config.broad_band[1], config.fs)
            A_test_broad = extract_log_bandpower(X_test_broad)
            
            X_test_fb = np.stack([apply_bandpass(X_test_noisy_std, l, h, config.fs) for l, h in config.filter_bank], axis=1)
            _, F_test_fb = extract_filterbank_log_bandpower(X_test_fb)
            
            # 3. Scale using clean scaler
            F_test_broad_scaled = scaler_broad.transform(A_test_broad)
            F_test_fb_scaled = scaler_fb.transform(F_test_fb)
            
            # 4. Evaluate Broad BP + SVM
            y_pred = svm_broad.predict(F_test_broad_scaled)
            results.append({
                'subject': subject_id, 'method': 'Broad-band BP + SVM', 
                'snr_db': snr, 'repetition': rep,
                'accuracy': accuracy_score(y_test, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
                'macro_f1': f1_score(y_test, y_pred, average='macro')
            })
            
            # 5. Evaluate Filter-bank BP + SVM
            y_pred = svm_fb.predict(F_test_fb_scaled)
            results.append({
                'subject': subject_id, 'method': 'Filter-bank BP + SVM', 
                'snr_db': snr, 'repetition': rep,
                'accuracy': accuracy_score(y_test, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
                'macro_f1': f1_score(y_test, y_pred, average='macro')
            })
            
            # 6. Evaluate CSP + LDA
            F_test_csp = csp_obj.transform(X_test_broad)
            y_pred = lda_csp.predict(F_test_csp)
            results.append({
                'subject': subject_id, 'method': 'CSP + LDA',
                'snr_db': snr, 'repetition': rep,
                'accuracy': accuracy_score(y_test, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
                'macro_f1': f1_score(y_test, y_pred, average='macro')
            })
            
            # 7. Evaluate FBCSP + LDA
            F_test_fbcsp_parts = []
            for b in range(n_bands):
                F_test_b = fbcsp_csps[b].transform(X_test_fb[:, b, :, :])
                F_test_fbcsp_parts.append(F_test_b)
            F_test_fbcsp_all = np.concatenate(F_test_fbcsp_parts, axis=1)
            F_test_fbcsp_sel = fbcsp_selector.transform(F_test_fbcsp_all) if fbcsp_selector is not None else F_test_fbcsp_all
            y_pred = lda_fbcsp.predict(F_test_fbcsp_sel)
            results.append({
                'subject': subject_id, 'method': 'FBCSP + LDA',
                'snr_db': snr, 'repetition': rep,
                'accuracy': accuracy_score(y_test, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
                'macro_f1': f1_score(y_test, y_pred, average='macro')
            })
            
    return results
