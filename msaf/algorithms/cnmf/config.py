"""Configuration for the C-NMF algorithm."""

config = {
    "h": 20,
    "R": 16,
    "rank": 3,
    "R_labels": 16,
    "rank_labels": 4,
    "niters": 500,
    # "min_max", "log", np.inf, -np.inf, float >= 0, None, or "auto": "log" for
    # the pitch class features (pcp and tonnetz), and np.inf for the rest
    "norm_feats": "auto",
}

# Parameters that change with barwise features
config_barwise = {
    "h": 5,
    "R": 4,
    "R_labels": 4,
}

algo_id = "cnmf"
is_boundary_type = True
is_label_type = True
