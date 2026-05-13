"""
classifiers_part2.py
Feature scaling and classification wrappers for Part II experiments.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

import config_part2 as cfg


def scale_features(F_train, F_test):
    """
    StandardScaler fit on training data only.

    Returns
    -------
    F_train_s, F_test_s, scaler
    """
    scaler = StandardScaler()
    F_train_s = scaler.fit_transform(F_train)
    F_test_s = scaler.transform(F_test)
    return F_train_s, F_test_s, scaler


def train_evaluate_svm(F_train, y_train, F_test, y_test):
    """
    Linear SVM with GridSearchCV on C (training CV only).

    Returns
    -------
    metrics : dict
    clf : trained estimator
    """
    param_grid = {'C': cfg.svm_C_grid}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.random_seed)

    svm = SVC(kernel='linear', random_state=cfg.random_seed)
    search = GridSearchCV(svm, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    search.fit(F_train, y_train)

    y_pred = search.predict(F_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': search.best_params_['C'],
    }
    return metrics, search.best_estimator_


def train_evaluate_lda(F_train, y_train, F_test, y_test):
    """
    LDA classifier.
    """
    lda = LinearDiscriminantAnalysis()
    lda.fit(F_train, y_train)
    y_pred = lda.predict(F_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'best_C': None,
    }
    return metrics, lda


def evaluate_feature_set(F_train, y_train, F_test, y_test, method_name,
                          use_lda=False):
    """
    End-to-end: scale → classify → return metrics dict with method name.
    """
    F_train_s, F_test_s, _ = scale_features(F_train, F_test)

    if use_lda:
        metrics, clf = train_evaluate_lda(F_train_s, y_train, F_test_s, y_test)
    else:
        metrics, clf = train_evaluate_svm(F_train_s, y_train, F_test_s, y_test)

    metrics['method'] = method_name
    metrics['feature_dim'] = F_train.shape[1]
    return metrics
