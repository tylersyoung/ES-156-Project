import numpy as np
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from mne.decoding import CSP

import config

def scale_features(F_train, F_test):
    """
    Scales features using standard normal scaling, fit on training data only.
    
    Parameters:
    F_train : array of shape (trials, features)
    F_test  : array of shape (trials, features)
    
    Returns:
    F_train_scaled, F_test_scaled, scaler
    """
    scaler = StandardScaler()
    F_train_scaled = scaler.fit_transform(F_train)
    F_test_scaled = scaler.transform(F_test)
    return F_train_scaled, F_test_scaled, scaler

def train_evaluate_svm(X_train, y_train, X_test, y_test):
    """
    Trains a linear SVM and tunes C using GridSearchCV with 5-fold CV.
    
    Returns:
    metrics : dict of accuracy, balanced_acc, macro_f1, best_C
    clf     : trained classifier
    """
    param_grid = {'C': config.svm_C_grid}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.random_seed)
    
    svm = SVC(kernel='linear', random_state=config.random_seed)
    clf = GridSearchCV(svm, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': clf.best_params_['C']
    }
    
    return metrics, clf.best_estimator_

def train_evaluate_lda(X_train, y_train, X_test, y_test):
    """
    Trains a Linear Discriminant Analysis classifier.
    
    Returns:
    metrics : dict of accuracy, balanced_acc, macro_f1
    clf     : trained classifier
    """
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train, y_train)
    
    y_pred = lda.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': None  # No C parameter for standard LDA
    }
    
    return metrics, lda

def train_evaluate_csp_lda(X_train_broad, y_train, X_test_broad, y_test, n_components=None):
    """
    Trains a CSP + LDA pipeline. 
    CSP is fit on training data only. Log-variance features are extracted.
    
    Parameters:
    X_train_broad : array of shape (trials, channels, samples)
    X_test_broad  : array of shape (trials, channels, samples)
    
    Returns:
    metrics : dict of accuracy, balanced_acc, macro_f1
    csp     : trained CSP object
    lda     : trained LDA classifier
    """
    if n_components is None:
        n_components = config.n_csp_components
    csp = CSP(n_components=n_components, reg='ledoit_wolf', log=True, norm_trace=False)
    
    # Fit and transform CSP on training
    F_train_csp = csp.fit_transform(X_train_broad, y_train)
    # Transform test
    F_test_csp = csp.transform(X_test_broad)
    
    # Train LDA
    lda = LinearDiscriminantAnalysis()
    lda.fit(F_train_csp, y_train)
    
    y_pred = lda.predict(F_test_csp)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': None
    }
    
    return metrics, csp, lda

def train_evaluate_fbcsp_lda(X_train_fb, y_train, X_test_fb, y_test,
                              n_components=None, top_k=None):
    """
    True FBCSP + LDA pipeline:
      1. For each filter-bank band, fit a separate CSP (log-variance features)
      2. Concatenate features across all bands
      3. Mutual-information-based feature selection (top-k features)
      4. Train LDA on selected features
    
    Parameters:
    X_train_fb : array of shape (trials, bands, channels, samples)
    X_test_fb  : array of shape (trials, bands, channels, samples)
    n_components : int, number of CSP components per band (default from config)
    top_k : int, number of features to select via MI (default from config)
    
    Returns:
    metrics : dict of accuracy, balanced_acc, macro_f1
    csps    : list of trained CSP objects (one per band)
    selector: trained SelectKBest object
    lda     : trained LDA classifier
    """
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    from functools import partial
    
    if n_components is None:
        n_components = config.n_csp_components
    if top_k is None:
        top_k = config.fbcsp_top_k
    
    n_bands = X_train_fb.shape[1]
    
    # Step 1 & 2: Per-band CSP → concatenate
    csps = []
    F_train_parts = []
    F_test_parts = []
    
    for b in range(n_bands):
        # Fit CSP per band on training data only
        n_comp_band = min(n_components, X_train_fb.shape[2])  # can't exceed channels
        csp = CSP(n_components=n_comp_band, reg='ledoit_wolf', log=True, norm_trace=False)
        
        F_train_b = csp.fit_transform(X_train_fb[:, b, :, :], y_train)
        F_test_b = csp.transform(X_test_fb[:, b, :, :])
        
        csps.append(csp)
        F_train_parts.append(F_train_b)
        F_test_parts.append(F_test_b)
    
    # Concatenate across bands: shape (trials, n_bands * n_components)
    F_train_all = np.concatenate(F_train_parts, axis=1)
    F_test_all = np.concatenate(F_test_parts, axis=1)
    
    # Step 3: Mutual-information feature selection
    # Skip MIBIF when total features <= top_k (nothing to discard)
    actual_k = min(top_k, F_train_all.shape[1])
    if actual_k >= F_train_all.shape[1]:
        # No selection needed — use all features
        F_train_sel = F_train_all
        F_test_sel = F_test_all
        selector = None
    else:
        mi_scorer = partial(mutual_info_classif, random_state=config.random_seed)
        selector = SelectKBest(score_func=mi_scorer, k=actual_k)
        F_train_sel = selector.fit_transform(F_train_all, y_train)
        F_test_sel = selector.transform(F_test_all)
    
    # Step 4: LDA
    lda = LinearDiscriminantAnalysis()
    lda.fit(F_train_sel, y_train)
    
    y_pred = lda.predict(F_test_sel)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': None
    }
    
    return metrics, csps, selector, lda

