import pandas as pd
import numpy as np
import logging
import os

from data_loader import load_subject_data
from preprocess import standardize_channels, apply_car, compute_filter_response
from features_part1 import compute_psd_trials, compute_class_average_psd
from experiments_part1 import run_clean_evaluation, run_noise_evaluation
from save_outputs import save_subject_data
import plotting
import config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def main():
    logging.info("Starting Part I Pipeline...")
    logging.info(f"Trial window: {config.trial_window} s post-cue")
    logging.info(f"CAR: {config.use_car}, CSP components: {config.n_csp_components}")
    
    # Ensure output directories exist
    os.makedirs('results', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    # Generate overall plots (Filter Response)
    w, h = compute_filter_response(config.broad_band[0], config.broad_band[1], config.fs)
    plotting.plot_filter_response(w, h, config.fs, "Butterworth Bandpass Filter Response (8-30 Hz)")
    
    all_clean_results = []
    all_noise_results = []
    
    # We evaluate on subjects 1 through 9 (standard BNCI2014001)
    subjects = list(range(1, 10))
    
    for subj in subjects:
        logging.info(f"Processing Subject {subj}...")
        
        # 1. Load Data
        X_train_win, y_train, X_test_win, y_test, channel_names = load_subject_data(subj)
        logging.info(f"  Loaded: train={X_train_win.shape}, test={X_test_win.shape}, "
                     f"window={X_train_win.shape[-1]/config.fs:.1f}s")
        
        # 2. Apply Common Average Reference (before standardization)
        if config.use_car:
            X_train_win = apply_car(X_train_win)
            X_test_win = apply_car(X_test_win)
        
        # Plot example raw trial for the first subject
        if subj == 1:
            plotting.plot_raw_eeg_example(X_train_win[0], channel_names, config.fs)
            
        # 3. Standardize
        X_train_std, X_test_std, mu, sigma = standardize_channels(X_train_win, X_test_win)
        
        # Save raw inputs / meta
        data_to_save = {
            'X_train_std': X_train_std,
            'X_test_std': X_test_std,
            'y_train': y_train,
            'y_test': y_test,
            'channel_names': channel_names,
            'standardization_params.npz': {'mu': mu, 'sigma': sigma}
        }
        
        # 4. PSD Analysis for Plotting (using standardized training data)
        if subj == 1:
            freqs, psd = compute_psd_trials(X_train_std, config.fs)
            class_avg_psd = compute_class_average_psd(psd, y_train)
            plotting.plot_class_average_psd(freqs, class_avg_psd, channel_names)
        
        # 5. Clean Evaluation (Filters, Features, Classifiers)
        clean_res, data_to_save = run_clean_evaluation(
            X_train_std, y_train, X_test_std, y_test, subj, data_to_save
        )
        all_clean_results.extend(clean_res)
        
        # Log per-subject results
        for r in clean_res:
            logging.info(f"  {r['method']}: acc={r['accuracy']:.3f}")
        
        # 6. Save Outputs for Part II
        save_subject_data(subj, data_to_save)
        
        # 7. Noise Sensitivity Experiment
        noise_res = run_noise_evaluation(
            X_train_std, y_train, X_test_std, y_test, subj, repetitions=10
        )
        all_noise_results.extend(noise_res)
        
    logging.info("All subjects processed. Generating summary results and plots.")
    
    # Compile Clean Results
    clean_df = pd.DataFrame(all_clean_results)
    clean_df.to_csv('results/part1_clean_results.csv', index=False)
    
    clean_summary = clean_df.groupby('method').agg(
        mean_accuracy=('accuracy', 'mean'),
        std_accuracy=('accuracy', 'std'),
        mean_balanced_accuracy=('balanced_accuracy', 'mean'),
        mean_macro_f1=('macro_f1', 'mean')
    ).reset_index()
    clean_summary.to_csv('results/part1_clean_summary.csv', index=False)

    
    logging.info("\n=== Table I: Clean Baseline Summary ===")
    logging.info(f"\n{clean_summary.to_string(index=False)}")
    
    # Compile Noise Results
    noise_df = pd.DataFrame(all_noise_results)
    noise_df.to_csv('results/part1_noise_results.csv', index=False)
    
    noise_summary = noise_df.groupby(['method', 'snr_db']).agg(
        mean_accuracy=('accuracy', 'mean'),
        std_accuracy=('accuracy', 'std'),
        mean_balanced_accuracy=('balanced_accuracy', 'mean'),
        mean_macro_f1=('macro_f1', 'mean')
    ).reset_index()
    noise_summary.to_csv('results/part1_noise_summary.csv', index=False)

    
    # Plot performance comparisons
    plotting.plot_accuracy_bar(clean_df)
    plotting.plot_accuracy_vs_snr(noise_summary)
    
    logging.info("Part I Pipeline Complete.")

if __name__ == "__main__":
    main()
