"""Config for the Structural Features algorithm.

The parameters follow Serrà et al. (2014), and are in seconds: the features
are analyzed with a hop of about `sf_hop` seconds, independently of the type
of features selected (e.g., beat-synchronous), whose frames are only used for
the output boundaries.
"""

config = {
    # Hop of the analysis, in seconds (the frame-synchronous features are
    # averaged to it)
    "sf_hop": 0.139,
    # Past context of each frame (embedding), in seconds (m)
    "m_embedded": 2.5,
    # Number of nearest neighbors in the recurrence plot, as a fraction of
    # the number of frames (kappa)
    "k_nearest": 0.03,
    # Length of the Gaussian kernel along time, in seconds (s_t)
    "time_kernel": 32,
    # Length of the Gaussian kernel along the lag, in seconds (s_l)
    "lag_kernel": 0.3,
    # Minimum height of the peaks of the normalized novelty curve (delta)
    "peak_thres": 0.05,
    # Window where a peak must be the maximum, in seconds (lambda)
    "peak_window": 6,
    # Normalization of the features: "log", "min_max", np.inf, -np.inf,
    # float >= 0, or None
    "bound_norm_feats": "log",
}

algo_id = "sf"
is_boundary_type = True
is_label_type = False
