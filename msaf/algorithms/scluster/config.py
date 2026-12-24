"""Config for the Spectral Clustering algorithm."""

# Spectral Clustering Params
config = {
    "num_layers": 10,  # How many hierarchical layers to compute (only for the hierarchical case)
    # How many unique labels to have (only for the flat case). If None, it
    # depends on the duration of the track: 1 + duration / scluster_k_dur
    # (seconds), between 2 and scluster_max_k
    "scluster_k": None,
    "scluster_k_dur": 50,
    "scluster_max_k": 8,
    # Segments shorter than this number of frames are merged with a neighbor
    # (only for the flat case, without given boundaries)
    "scluster_min_seg": 8,
    "evec_smooth": 9,
    "rec_smooth": 9,
    "rec_width": 9,
}

# Parameters that change with barwise features
config_barwise = {
    "scluster_min_seg": 3,
    "evec_smooth": 5,
    "rec_smooth": 3,
    "rec_width": 3,
}

algo_id = "scluster"
is_boundary_type = True
is_label_type = True
