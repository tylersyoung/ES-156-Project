# config_part2.py

# Graph construction method
graph_method = "hybrid_topk"

# Top-k sparsification grid and default
k_neighbors_grid = [3, 4, 5, 6]
default_k_neighbors = 4

# Geometry weighting (0 = functional only, 1 = geometry only)
lambda_geometry_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
default_lambda_geometry = 0.5

# Geometry kernel bandwidth (for RBF kernel on distances)
geo_sigma = 0.5

# Whether to use filter-bank or broad-band features
use_filterbank = True

# Spectral truncation grid for Hodge coefficients
spectral_k_grid = [4, 8, 16, 32, 64]

# SVM hyperparameter grid (same as Part I for consistency)
svm_C_grid = [1e-3, 1e-2, 1e-1, 1, 10, 100]

# Random seed
random_seed = 156

# Numerical tolerance
eps = 1e-8

# Output directories
figures_dir = "figures_part2"
results_dir = "results_part2"
processed_dir = "processed_part2"
