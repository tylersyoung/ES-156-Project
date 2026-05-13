"""
experiments_part3.py
All Part III experiments: AWGN robustness, compression, combined features,
runtime, and statistical tests.
"""

import os, time, json, logging
import numpy as np
import pandas as pd
from scipy import stats, linalg as la, sparse
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

import config_part3 as cfg
from part3_loaders import load_subject
from part3_noise import add_awgn, make_seed
from part3_feature_recompute import (
    recompute_node_bp, recompute_graph_spectral,
    recompute_gradient_edge,
    recompute_hodge_spectral, truncate_hodge,
    recompute_hodge_energy,
)
from edge_flows import compute_sinphase_edge_flows, compute_dwpli_edge_flows

log = logging.getLogger(__name__)
#  Helpers

def _fit_svm(F_train, y_train):
    """Fit scaler + tuned linear SVM on training data. Returns scaler, clf."""
    scaler = StandardScaler().fit(F_train)
    F_s = scaler.transform(F_train)
    cv = StratifiedKFold(5, shuffle=True, random_state=cfg.random_seed)
    gs = GridSearchCV(SVC(kernel="linear", random_state=cfg.random_seed),
                      {"C": cfg.svm_C_grid}, cv=cv, scoring="accuracy", n_jobs=-1)
    gs.fit(F_s, y_train)
    return scaler, gs.best_estimator_, gs.best_params_["C"]

def _predict(scaler, clf, F_test, y_test):
    F_s = scaler.transform(F_test)
    yp = clf.predict(F_s)
    return {
        "accuracy": accuracy_score(y_test, yp),
        "balanced_accuracy": balanced_accuracy_score(y_test, yp),
        "macro_f1": f1_score(y_test, yp, average="macro"),
    }

def _subspace_bases(B1, B2, eigenvalues, U, tol=1e-8):
    B1T = B1.T.toarray() if sparse.issparse(B1) else B1.T
    B2d = B2.toarray() if sparse.issparse(B2) else B2
    Q_e = la.orth(B1T)
    Q_c = la.orth(B2d) if B2d.shape[1] > 0 else np.zeros((B1T.shape[0], 0))
    Q_h = U[:, eigenvalues < tol]
    return Q_e, Q_c, Q_h
#  A. AWGN Robustness

def experiment_awgn():
    log.info("=== Experiment A: AWGN Robustness ===")
    rows = []

    for subj in cfg.subjects:
        log.info(f"  Subject {subj}")
        S = load_subject(subj)
        y_tr, y_te = S["y_train"], S["y_test"]
        edges = S["edges"]
        V = S["graph_eigenvectors"]
        U = S["hodge_eigenvectors"]
        evals = S["hodge_eigenvalues"]
        Q_e, Q_c, Q_h = _subspace_bases(S["B1"], S["B2"], evals, U)

        # ---- clean training features (fit once) ----
        F_tr_node = S["F_train_filterbank"]
        F_tr_graph = S["F_train_graph_full"]
        F_tr_grad = S["F_train_edge_grad"]
        F_tr_sinphase = S["F_train_edge_sinphase"]
        F_tr_dwpli = S["F_train_edge_dwpli"]
        F_tr_hfull = S["F_train_hodge_dwpli_full"]
        Yhat_tr = S["Yhat_phase_train"]
        B_bands = Yhat_tr.shape[1]
        k_compact = min(8, Yhat_tr.shape[2])
        F_tr_hk8 = truncate_hodge(Yhat_tr, k_compact)
        F_tr_henergy = S["F_train_hodge_dwpli_energy"]
        F_tr_node_hk8 = np.hstack([F_tr_node, F_tr_hk8])
        F_tr_node_hen = np.hstack([F_tr_node, F_tr_henergy])

        methods_train = {
            "Node BP + SVM":              F_tr_node,
            "Graph spectral + SVM":       F_tr_graph,
            "Gradient edge-flow + SVM":   F_tr_grad,
            "Phase edge-flow (sin) + SVM": F_tr_sinphase,
            "Phase edge-flow (dWPLI) + SVM": F_tr_dwpli,
            "Full Hodge phase (dWPLI) + SVM": F_tr_hfull,
            "Compact Hodge k=8 (dWPLI) + SVM": F_tr_hk8,
            "Node + Compact Hodge k=8 (dWPLI) + SVM": F_tr_node_hk8,
            "Node + Hodge energy (dWPLI) + SVM":  F_tr_node_hen,
        }

        fitted = {}
        for mname, F_tr in methods_train.items():
            sc, clf, bestC = _fit_svm(F_tr, y_tr)
            fitted[mname] = (sc, clf, bestC)

        for snr_idx, snr in enumerate(cfg.snr_levels):
            for rep in range(cfg.noise_repetitions):
                seed = make_seed(cfg.random_seed, subj, snr_idx, rep)
                rng = np.random.default_rng(seed)

                # Add noise to standardised EEG
                X_te_noisy, emp_snr = add_awgn(S["X_test_std"], snr, rng)

                # Recompute features
                A_fb_n, F_node_n, X_fb_n = recompute_node_bp(X_te_noisy)
                F_graph_n = recompute_graph_spectral(A_fb_n, V)
                F_grad_n = recompute_gradient_edge(A_fb_n, edges)
                Y_sinphase_n = compute_sinphase_edge_flows(X_fb_n, edges)
                F_sinphase_n = Y_sinphase_n.reshape(Y_sinphase_n.shape[0], -1)
                Y_dwpli_n = compute_dwpli_edge_flows(X_fb_n, edges)
                F_dwpli_n = Y_dwpli_n.reshape(Y_dwpli_n.shape[0], -1)
                
                Yhat_n = recompute_hodge_spectral(Y_dwpli_n, U)
                F_hfull_n = Yhat_n.reshape(Yhat_n.shape[0], -1)
                F_hk8_n = truncate_hodge(Yhat_n, k_compact)
                F_hen_n = recompute_hodge_energy(Y_dwpli_n, Q_e, Q_c, Q_h)
                F_node_hk8_n = np.hstack([F_node_n, F_hk8_n])
                F_node_hen_n = np.hstack([F_node_n, F_hen_n])

                test_feats = {
                    "Node BP + SVM":              F_node_n,
                    "Graph spectral + SVM":       F_graph_n,
                    "Gradient edge-flow + SVM":   F_grad_n,
                    "Phase edge-flow (sin) + SVM": F_sinphase_n,
                    "Phase edge-flow (dWPLI) + SVM": F_dwpli_n,
                    "Full Hodge phase (dWPLI) + SVM": F_hfull_n,
                    "Compact Hodge k=8 (dWPLI) + SVM": F_hk8_n,
                    "Node + Compact Hodge k=8 (dWPLI) + SVM": F_node_hk8_n,
                    "Node + Hodge energy (dWPLI) + SVM":  F_node_hen_n,
                }

                for mname, F_te in test_feats.items():
                    sc, clf, bestC = fitted[mname]
                    m = _predict(sc, clf, F_te, y_te)
                    rows.append({
                        "subject": subj, "method": mname,
                        "snr_db": snr, "repetition": rep,
                        "empirical_snr_db": emp_snr,
                        "feature_dim": F_te.shape[1],
                        "best_C": bestC,
                        **m,
                    })

    df = pd.DataFrame(rows)
    return df
#  B. Spectral truncation / compression

def experiment_compression():
    log.info("=== Experiment B: Compression ===")
    hodge_rows, graph_rows, combined_rows = [], [], []

    for subj in cfg.subjects:
        S = load_subject(subj)
        y_tr, y_te = S["y_train"], S["y_test"]
        Yhat_tr = S["Yhat_phase_train"]
        Yhat_te = S["Yhat_phase_test"]
        V = S["graph_eigenvectors"]
        A_tr = S["A_train_filterbank"]
        A_te = S["A_test_filterbank"]
        F_node_tr = S["F_train_filterbank"]
        F_node_te = S["F_test_filterbank"]
        n_bands = A_tr.shape[1]
        n_edges = Yhat_tr.shape[2]
        N = A_tr.shape[2]

        # B1 — Hodge
        for k in cfg.hodge_k_grid:
            if k > n_edges:
                continue
            Ftr = truncate_hodge(Yhat_tr, k)
            Fte = truncate_hodge(Yhat_te, k)
            sc, clf, bC = _fit_svm(Ftr, y_tr)
            m = _predict(sc, clf, Fte, y_te)
            hodge_rows.append({"subject": subj, "k": k,
                               "feature_dim": Ftr.shape[1], "best_C": bC, **m})

        # B2 — Graph
        Ahat_tr = (A_tr @ V)   # (trials, bands, N)
        Ahat_te = (A_te @ V)
        for k0 in cfg.graph_k_grid:
            if k0 > N:
                continue
            Ftr = Ahat_tr[:, :, :k0].reshape(len(y_tr), -1)
            Fte = Ahat_te[:, :, :k0].reshape(len(y_te), -1)
            sc, clf, bC = _fit_svm(Ftr, y_tr)
            m = _predict(sc, clf, Fte, y_te)
            graph_rows.append({"subject": subj, "k": k0,
                               "feature_dim": Ftr.shape[1], "best_C": bC, **m})

        # B3 — Node + Hodge
        for k in cfg.hodge_k_grid:
            if k > n_edges:
                continue
            Ftr = np.hstack([F_node_tr, truncate_hodge(Yhat_tr, k)])
            Fte = np.hstack([F_node_te, truncate_hodge(Yhat_te, k)])
            sc, clf, bC = _fit_svm(Ftr, y_tr)
            m = _predict(sc, clf, Fte, y_te)
            combined_rows.append({"subject": subj, "k": k,
                                  "feature_dim": Ftr.shape[1], "best_C": bC, **m})

    return pd.DataFrame(hodge_rows), pd.DataFrame(graph_rows), pd.DataFrame(combined_rows)
#  C. Combined-feature complementarity

def experiment_combined():
    log.info("=== Experiment C: Combined features ===")
    rows = []

    for subj in cfg.subjects:
        S = load_subject(subj)
        y_tr, y_te = S["y_train"], S["y_test"]
        F_node_tr = S["F_train_filterbank"]
        F_node_te = S["F_test_filterbank"]
        Yhat_tr = S["Yhat_phase_train"]
        Yhat_te = S["Yhat_phase_test"]
        n_edges = Yhat_tr.shape[2]
        k8 = min(8, n_edges)
        k16 = min(16, n_edges)

        combos = {
            "Node BP + SVM":
                (F_node_tr, F_node_te),
            "Node + Graph spectral + SVM":
                (np.hstack([F_node_tr, S["F_train_graph_full"]]),
                 np.hstack([F_node_te, S["F_test_graph_full"]])),
            "Node + Gradient edge + SVM":
                (np.hstack([F_node_tr, S["F_train_edge_grad"]]),
                 np.hstack([F_node_te, S["F_test_edge_grad"]])),
            "Node + Phase edge (sin) + SVM":
                (np.hstack([F_node_tr, S["F_train_edge_sinphase"]]),
                 np.hstack([F_node_te, S["F_test_edge_sinphase"]])),
            "Node + Phase edge (dWPLI) + SVM":
                (np.hstack([F_node_tr, S["F_train_edge_dwpli"]]),
                 np.hstack([F_node_te, S["F_test_edge_dwpli"]])),
            "Node + Compact Hodge k=8 (dWPLI) + SVM":
                (np.hstack([F_node_tr, truncate_hodge(Yhat_tr, k8)]),
                 np.hstack([F_node_te, truncate_hodge(Yhat_te, k8)])),
            "Node + Compact Hodge k=16 (dWPLI) + SVM":
                (np.hstack([F_node_tr, truncate_hodge(Yhat_tr, k16)]),
                 np.hstack([F_node_te, truncate_hodge(Yhat_te, k16)])),
            "Node + Hodge energy (dWPLI) + SVM":
                (np.hstack([F_node_tr, S["F_train_hodge_dwpli_energy"]]),
                 np.hstack([F_node_te, S["F_test_hodge_dwpli_energy"]])),
        }

        for mname, (Ftr, Fte) in combos.items():
            sc, clf, bC = _fit_svm(Ftr, y_tr)
            m = _predict(sc, clf, Fte, y_te)
            rows.append({"subject": subj, "method": mname,
                         "feature_dim": Ftr.shape[1], "best_C": bC, **m})

    return pd.DataFrame(rows)
#  D. Runtime

def experiment_runtime():
    log.info("=== Experiment D: Runtime ===")
    rows = []
    subj = 1  # representative subject
    S = load_subject(subj)
    y_tr, y_te = S["y_train"], S["y_test"]
    edges = S["edges"]
    V = S["graph_eigenvectors"]
    U = S["hodge_eigenvectors"]
    evals = S["hodge_eigenvalues"]
    Q_e, Q_c, Q_h = _subspace_bases(S["B1"], S["B2"], evals, U)
    X_te_std = S["X_test_std"]

    # Prepare clean training features + classifiers for each method
    F_node_tr = S["F_train_filterbank"]
    Yhat_tr = S["Yhat_phase_train"]
    k8 = min(8, Yhat_tr.shape[2])

    method_specs = {
        "Node BP + SVM": {
            "train": F_node_tr,
            "extract": lambda X: recompute_node_bp(X)[1],
        },
        "Graph spectral + SVM": {
            "train": S["F_train_graph_full"],
            "extract": lambda X: recompute_graph_spectral(recompute_node_bp(X)[0], V),
        },
        "Gradient edge-flow + SVM": {
            "train": S["F_train_edge_grad"],
            "extract": lambda X: recompute_gradient_edge(recompute_node_bp(X)[0], edges),
        },
        "Phase edge-flow (sin) + SVM": {
            "train": S["F_train_edge_sinphase"],
            "extract": lambda X: compute_sinphase_edge_flows(recompute_node_bp(X)[2], edges).reshape(X.shape[0], -1),
        },
        "Phase edge-flow (dWPLI) + SVM": {
            "train": S["F_train_edge_dwpli"],
            "extract": lambda X: compute_dwpli_edge_flows(recompute_node_bp(X)[2], edges).reshape(X.shape[0], -1),
        },
        "Full Hodge phase (dWPLI) + SVM": {
            "train": S["F_train_hodge_dwpli_full"],
            "extract": lambda X: recompute_hodge_spectral(
                compute_dwpli_edge_flows(recompute_node_bp(X)[2], edges), U
            ).reshape(X.shape[0], -1),
        },
        "Compact Hodge k=8 (dWPLI) + SVM": {
            "train": truncate_hodge(Yhat_tr, k8),
            "extract": lambda X: truncate_hodge(
                recompute_hodge_spectral(
                    compute_dwpli_edge_flows(recompute_node_bp(X)[2], edges), U
                ), k8),
        },
        "Node + Compact Hodge k=8 (dWPLI) + SVM": {
            "train": np.hstack([F_node_tr, truncate_hodge(Yhat_tr, k8)]),
            "extract": lambda X: np.hstack([
                recompute_node_bp(X)[1],
                truncate_hodge(recompute_hodge_spectral(
                    compute_dwpli_edge_flows(recompute_node_bp(X)[2], edges), U
                ), k8),
            ]),
        },
    }

    for mname, spec in method_specs.items():
        sc, clf, bC = _fit_svm(spec["train"], y_tr)
        m_clean = _predict(sc, clf,
                           spec["extract"](X_te_std) if mname != "Node BP + SVM"
                           else S["F_test_filterbank"],
                           y_te)

        # Time feature extraction
        _ = spec["extract"](X_te_std)  # warm-up
        t_ext = []
        for _ in range(cfg.timing_reps):
            t0 = time.perf_counter()
            F_te = spec["extract"](X_te_std)
            t_ext.append(time.perf_counter() - t0)
        ext_ms = np.mean(t_ext) * 1000 / len(y_te)

        # Time inference
        F_te = spec["extract"](X_te_std)
        F_s = sc.transform(F_te)
        _ = clf.predict(F_s)  # warm-up
        t_inf = []
        for _ in range(cfg.timing_reps):
            t0 = time.perf_counter()
            clf.predict(sc.transform(F_te))
            t_inf.append(time.perf_counter() - t0)
        inf_ms = np.mean(t_inf) * 1000 / len(y_te)

        rows.append({
            "subject": subj, "method": mname,
            "feature_dim": F_te.shape[1],
            "feature_extraction_ms": ext_ms,
            "inference_ms": inf_ms,
            "total_ms": ext_ms + inf_ms,
            "accuracy": m_clean["accuracy"],
        })

    return pd.DataFrame(rows)
#  E. Statistical tests

def experiment_stats(combined_df, awgn_df=None):
    log.info("=== Experiment E: Statistical tests ===")
    rows = []

    def _paired(a, b, label, condition="clean"):
        diff = a - b
        md = float(np.mean(diff))
        mdd = float(np.median(diff))
        try:
            stat, pval = stats.wilcoxon(diff)
        except ValueError:
            pval = 1.0
        rows.append({"comparison": label, "condition": condition,
                     "mean_difference": md, "median_difference": mdd,
                     "test_name": "Wilcoxon", "p_value": float(pval)})

    # Clean paired tests from combined experiment
    pivot = combined_df.pivot(index="subject", columns="method", values="accuracy")
    node = pivot["Node BP + SVM"].values

    for m in pivot.columns:
        if m == "Node BP + SVM":
            continue
        _paired(pivot[m].values, node, f"{m} vs Node BP", "clean")

    # Low-SNR paired if available
    if awgn_df is not None:
        for snr in [-10]:
            d = awgn_df[awgn_df["snr_db"] == snr]
            subj_mean = d.groupby(["subject", "method"])["accuracy"].mean().reset_index()
            piv = subj_mean.pivot(index="subject", columns="method", values="accuracy")
            if "Node BP + SVM" not in piv.columns:
                continue
            node_n = piv["Node BP + SVM"].values
            for m in piv.columns:
                if m == "Node BP + SVM":
                    continue
                _paired(piv[m].values, node_n, f"{m} vs Node BP", f"SNR={snr}")

    return pd.DataFrame(rows)
