import matplotlib.pyplot as plt
import numpy as np
import os
import ieee_style

ieee_style.set_ieee_style()

def save_fig(fig, filename):
    """Saves figure in both PNG and PDF formats."""
    fig.savefig(f"figures/{filename}.png", dpi=300, bbox_inches='tight')

def plot_filter_response(w, h, fs, title="Butterworth Bandpass Filter Response (8-30 Hz)"):
    fig, ax = plt.subplots(figsize=(8, 4))
    
    # Plot magnitude response in dB
    mag = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
    ax.plot(w, mag, 'b-')
    ax.set_title(title)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.grid(True)
    ax.set_xlim([0, fs/2])
    ax.set_ylim([-60, 5])
    
    # Add vertical lines for cutoff frequencies if this is 8-30Hz
    if "8-30" in title:
        ax.axvline(8, color='k', linestyle='--', alpha=0.5)
        ax.axvline(30, color='k', linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    save_fig(fig, "filter_response_8_30")
    plt.close(fig)

def plot_class_average_psd(freqs, class_avg_psd, channel_names, classes=['Left Hand', 'Right Hand']):
    """
    Plots the class-average PSD for key sensorimotor channels (C3, Cz, C4).
    """
    target_channels = ['C3', 'Cz', 'C4']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    
    for i, ch_name in enumerate(target_channels):
        if ch_name in channel_names:
            ch_idx = channel_names.index(ch_name)
            
            axes[i].plot(freqs, class_avg_psd[0, ch_idx, :], label=classes[0], color='C0')
            axes[i].plot(freqs, class_avg_psd[1, ch_idx, :], label=classes[1], color='C1')
            
            axes[i].set_title(f"Channel {ch_name}")
            axes[i].set_xlabel("Frequency (Hz)")
            axes[i].set_xlim([0, 40]) # focus on motor imagery band
            axes[i].grid(True)
            if i == 0:
                axes[i].set_ylabel("PSD")
                axes[i].legend()
                
    plt.tight_layout()
    save_fig(fig, "psd_C3_C4_Cz_left_vs_right")
    plt.close(fig)

def plot_accuracy_bar(results_df):
    """
    Plots a bar chart of mean clean accuracy by method with error bars.
    """
    summary = results_df.groupby('method')['accuracy'].agg(['mean', 'std']).reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(summary['method'], summary['mean'], yerr=summary['std'], capsize=5, color='skyblue', edgecolor='black')
    
    ax.set_title("Clean Baseline Classification Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim([0.4, 1.0])
    ax.axhline(0.5, color='r', linestyle='--', label='Chance Level')
    ax.legend()
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    save_fig(fig, "part1_clean_accuracy_bar")
    plt.close(fig)

def plot_accuracy_vs_snr(noise_summary_df):
    """
    Plots accuracy vs SNR for Part I baselines.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    methods = noise_summary_df['method'].unique()
    
    for m in methods:
        data = noise_summary_df[noise_summary_df['method'] == m].sort_values('snr_db', ascending=False)
        ax.errorbar(data['snr_db'], data['mean_accuracy'], yerr=data['std_accuracy'], label=m, marker='o', capsize=4)
        
    ax.set_title("Robustness to Additive White Gaussian Noise")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.invert_xaxis()  # higher SNR to the left
    ax.axhline(0.5, color='r', linestyle='--', label='Chance Level')
    
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    save_fig(fig, "part1_accuracy_vs_snr")
    plt.close(fig)

def plot_raw_eeg_example(X_trial, channel_names, fs, title="Example Raw EEG Trial"):
    """
    Plots a few channels of a single EEG trial.
    """
    target_channels = ['C3', 'Cz', 'C4']
    time = np.arange(X_trial.shape[1]) / fs
    
    fig, axes = plt.subplots(len(target_channels), 1, figsize=(10, 6), sharex=True)
    
    for i, ch_name in enumerate(target_channels):
        if ch_name in channel_names:
            ch_idx = channel_names.index(ch_name)
            axes[i].plot(time, X_trial[ch_idx, :], color='k')
            axes[i].set_ylabel(ch_name)
            axes[i].grid(True)
            
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(title)
    
    plt.tight_layout()
    save_fig(fig, "raw_eeg_example")
    plt.close(fig)
