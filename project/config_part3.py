# config_part3.py

# AWGN noise levels (dB)
snr_levels = [20, 10, 0, -5, -10]

# Number of Monte-Carlo noise repetitions per subject/SNR
noise_repetitions = 10

# Hodge spectral truncation grid
hodge_k_grid = [4, 8, 16, 32]

# Graph spectral truncation grid
graph_k_grid = [4, 8, 16, 22]

# SVM hyperparameter grid
svm_C_grid = [1e-3, 1e-2, 1e-1, 1, 10, 100]

# Random seed
random_seed = 156

# Numerical tolerance
eps = 1e-8

# Runtime timing repetitions
timing_reps = 20

# Subjects
subjects = list(range(1, 10))

# Output directories
figures_dir = "figures_part3"
results_dir = "results_part3"
