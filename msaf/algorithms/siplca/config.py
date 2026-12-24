"""Config for the Shift-Invariant PLCA algorithm."""

# SI-PLCA Params
config = {
    "siplca_rank": 10,  # Initial number of patterns
    "win": 32,  # Length of the patterns, in frames (beats by default)
    "niter": 100,  # Number of EM iterations
    "alpha_z": -0.01,  # Sparsity of the pattern weights (relative to frames)
    "alpha_h": -0.02,  # Sparsity of the pattern activations
    "switch_penalty": 8.0,  # Penalty for changing labels between frames
}

# Parameters that change with barwise features
config_barwise = {
    "win": 8,
}

algo_id = "siplca"
is_boundary_type = True
is_label_type = True
