"""Configuration file for the Correlation Block-Matching method."""

# Algorithm Params
config = {
    "ssm_type": "rbf",
    "penalty_weight": 1,
    "penalty_func": "modulo8",
    "bands_number": 7,
    "max_size": 32,
}

# Parameters that change with barwise features
config_barwise = {
    "bands_number": 15,
}
