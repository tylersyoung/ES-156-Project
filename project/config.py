# config.py

# Part I Configuration Hyperparameters

# Sampling rate
fs = 250

# Trial window boundaries in seconds (relative to cue onset)
# Standard motor-imagery window: 0.5–2.5 s post-cue (0.5 s reaction time)
trial_window = (0.5, 2.5)

# Classes to keep (0=left_hand, 1=right_hand)
selected_classes = ["left_hand", "right_hand"]

# Broad-band frequency range (Hz)
broad_band = (8, 30)

# Filter-bank frequency ranges (Hz)
filter_bank = [(8, 12), (12, 20), (20, 30)]

# CSP settings
n_csp_components = 6   # 3 per class (top 3 + bottom 3 eigenvalue directions)

# FBCSP settings
fbcsp_top_k = 12       # number of features to keep after MI-based selection

# Common Average Reference
use_car = True

# SVM Hyperparameter Grid for GridSearchCV
svm_C_grid = [1e-3, 1e-2, 1e-1, 1, 10, 100]

# Noise sensitivity levels (Signal-to-Noise Ratio in dB)
snr_levels = [20, 10, 0, -5, -10]

# Random seed for reproducibility
random_seed = 156
