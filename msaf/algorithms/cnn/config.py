"""Config for the Convolutional Neural Network algorithm."""

config = {
    # Network to use, from 0 to 4, or None for the average of all of them,
    # which is more accurate. Each one was trained without a fifth of the
    # songs, so that it can be evaluated on them
    "cnn_model": None,
    # Minimum height of the peaks, over the average around them: a lower value
    # finds more boundaries
    "cnn_peak_thres": 0.28,
    # Minimum distance between boundaries, in seconds
    "cnn_peak_window": 6.0,
    # Seconds of the average, before and after each peak
    "cnn_mean_before": 12.0,
    "cnn_mean_after": 6.0,
}
