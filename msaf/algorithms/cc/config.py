"""Config for the Constrained Clustering algorithm."""

# Constrained Clustering Params
config = {
    "n_pca": 20,  # Number of principal components of the features
    "hmm_states": 40,  # Number of HMM states ("timbre types")
    "hmm_iter": 10,  # Number of EM iterations to train the HMM
    "hist_win": 15,  # Frames in the window of the state histograms
    "n_types": 5,  # Number of segment types
    "min_seg_frames": 16,  # Minimum length of the segments, in frames
    "seg_penalty": 1.0,  # Penalty for each new segment
    "cc_iter": 20,  # Maximum number of clustering iterations
}

# Parameters that change with barwise features
config_barwise = {
    "hist_win": 5,
    "min_seg_frames": 4,
}

algo_id = "cc"
is_boundary_type = True
is_label_type = True
