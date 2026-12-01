"""Structural segmentation by constrained clustering.

Implemented from the description in:

    Levy, M., & Sandler, M. (2008). Structural Segmentation of Musical Audio
    by Constrained Clustering. IEEE Transactions on Audio, Speech, and
    Language Processing, 16(2), 318-326.

The frames are first labeled with the states of a Gaussian HMM, which act as
"timbre types". Each frame is then described by the histogram of the states
in a window around it, and these histograms are clustered into segment types,
with the constraint that segments last at least a minimum number of frames.
"""

import numpy as np
import sklearn.cluster
import sklearn.decomposition

EPS = np.finfo(float).eps


def _log_gaussian(X, means, variances):
    """Log likelihood of each frame (T x D) under each diagonal Gaussian
    (N x D), as a T x N matrix."""
    return -0.5 * (
        np.log(2 * np.pi * variances).sum(axis=1)[None, :]
        + (((X[:, None, :] - means[None]) ** 2) / variances[None]).sum(axis=2)
    )


def _forward_backward(log_B, log_A, log_pi):
    """Posteriors of the states (T x N) and expected transition counts (N x N)
    of an HMM, with the scaled forward-backward algorithm."""
    T, N = log_B.shape
    B = np.exp(log_B - log_B.max(axis=1, keepdims=True))
    A = np.exp(log_A)
    alpha = np.zeros((T, N))
    beta = np.ones((T, N))
    scale = np.zeros(T)
    alpha[0] = np.exp(log_pi) * B[0]
    scale[0] = alpha[0].sum()
    alpha[0] /= scale[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * B[t]
        scale[t] = alpha[t].sum()
        alpha[t] /= scale[t]
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t + 1] * beta[t + 1]) / scale[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = A * (alpha[:-1].T @ (B[1:] * beta[1:] / scale[1:, None]))
    return gamma, xi


def _viterbi(log_B, log_A, log_pi):
    """Most likely state sequence of an HMM."""
    T, N = log_B.shape
    delta = log_pi + log_B[0]
    back = np.zeros((T, N), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + log_A
        back[t] = np.argmax(scores, axis=0)
        delta = scores[back[t], np.arange(N)] + log_B[t]
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(delta)
    for t in range(T - 1, 0, -1):
        states[t - 1] = back[t, states[t]]
    return states


def hmm_states(X, n_states, n_iter, rng=None):
    """Fits a Gaussian HMM with diagonal covariances to the frames X (T x D)
    with EM, and returns the most likely state of each frame."""
    T, D = X.shape
    n_states = max(1, min(n_states, T))
    seed = None if rng is None else int(rng.integers(2**31))
    km = sklearn.cluster.KMeans(n_clusters=n_states, n_init=1, random_state=seed)
    init = km.fit_predict(X)
    var_floor = 1e-3 * X.var(axis=0).mean() + EPS

    # Initialize from the k-means clusters
    means = km.cluster_centers_
    variances = np.full((n_states, D), X.var(axis=0) + var_floor)
    for i in range(n_states):
        if np.sum(init == i) > 1:
            variances[i] = X[init == i].var(axis=0) + var_floor
    counts = np.ones((n_states, n_states))
    np.add.at(counts, (init[:-1], init[1:]), 1)
    log_A = np.log(counts / counts.sum(axis=1, keepdims=True))
    log_pi = np.full(n_states, -np.log(n_states))

    for _ in range(n_iter):
        log_B = _log_gaussian(X, means, variances)
        gamma, xi = _forward_backward(log_B, log_A, log_pi)
        occ = gamma.sum(axis=0) + EPS
        means = (gamma.T @ X) / occ[:, None]
        variances = (gamma.T @ X**2) / occ[:, None] - means**2
        variances = np.maximum(variances, 0) + var_floor
        log_A = np.log(xi / np.maximum(xi.sum(axis=1, keepdims=True), EPS) + EPS)
        log_pi = np.log(gamma[0] + EPS)

    return _viterbi(_log_gaussian(X, means, variances), log_A, log_pi)


def state_histograms(states, n_states, win):
    """Histogram of the states in a window of `win` frames centered on each
    frame, normalized to sum to one."""
    T = len(states)
    onehot = np.zeros((T, n_states))
    onehot[np.arange(T), states] = 1
    csum = np.vstack([np.zeros(n_states), np.cumsum(onehot, axis=0)])
    half = win // 2
    lo = np.clip(np.arange(T) - half, 0, T)
    hi = np.clip(np.arange(T) + win - half, 0, T)
    hist = csum[hi] - csum[lo]
    return hist / hist.sum(axis=1, keepdims=True)


def _min_other(values):
    """For each k, the minimum of `values` over the other indices, and its
    index."""
    K = len(values)
    if K == 1:
        return np.array([np.inf]), np.array([0])
    order = np.argsort(values)
    j = np.where(np.arange(K) == order[0], order[1], order[0])
    return values[j], j


def _min_duration_viterbi(cost, min_dur, penalty):
    """Labels each frame (cost: T x K, lower is better) minimizing the total
    cost plus a penalty per label change, with segments of at least `min_dur`
    frames (except the last one, which can be cut by the end of the track).

    The states are (k, d): label k, d + 1 frames into its segment, saturating
    at d = min_dur - 1, from where a segment of another label can start.
    """
    T, K = cost.shape
    m = max(1, min(min_dur, T))
    acc = np.full((K, m), np.inf)
    acc[:, 0] = cost[0]
    # Previous state of each state, as (label, d)
    back = np.zeros((T, K, m, 2), dtype=int)
    ks = np.arange(K)
    for t in range(1, T):
        new = np.full((K, m), np.inf)
        prev = np.zeros((K, m, 2), dtype=int)
        # Continue the segment
        if m > 1:
            new[:, 1:] = acc[:, :-1]
            prev[:, 1:, 0] = ks[:, None]
            prev[:, 1:, 1] = np.arange(m - 1)[None, :]
        stay = acc[:, m - 1]
        better = stay < new[:, m - 1] if m > 1 else np.ones(K, dtype=bool)
        new[better, m - 1] = stay[better]
        prev[better, m - 1] = np.c_[ks[better], np.full(better.sum(), m - 1)]
        # Start a new segment after a finished one of another label
        switch, j = _min_other(stay)
        switch = switch + penalty
        better = switch < new[:, 0]
        new[better, 0] = switch[better]
        prev[better, 0] = np.c_[j[better], np.full(better.sum(), m - 1)]
        acc = new + cost[t][:, None]
        back[t] = prev

    k, d = np.unravel_index(np.argmin(acc), acc.shape)
    labels = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        labels[t] = k
        k, d = back[t, k, d]
    return labels


def constrained_clustering(hist, n_types, min_dur, penalty, n_iter, rng=None):
    """Clusters the histograms (T x N) into `n_types` segment types, using the
    Kullback-Leibler divergence to the type centroids, segments of at least
    `min_dur` frames, and a penalty per segment."""
    T = len(hist)
    n_types = max(1, min(n_types, T))
    seed = None if rng is None else int(rng.integers(2**31))
    km = sklearn.cluster.KMeans(n_clusters=n_types, n_init=10, random_state=seed)
    labels = km.fit_predict(hist)
    log_h = np.log(hist + EPS)
    for _ in range(n_iter):
        centroids = np.array(
            [
                hist[labels == k].mean(axis=0)
                if np.any(labels == k)
                else hist.mean(axis=0)
                for k in range(n_types)
            ]
        )
        # KL(h_t || c_k) for each frame and type
        cost = (hist * log_h).sum(axis=1)[:, None] - hist @ np.log(centroids + EPS).T
        new_labels = _min_duration_viterbi(cost, min_dur, penalty)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels


def segment(F, config, rng=None):
    """Segments the features F (frames x dims) by constrained clustering.

    Returns
    -------
    bound_idxs: np.array
        Boundaries in frame indices, including the first and last frames.
    labels: np.array
        Label of each segment.
    """
    rng = np.random.default_rng() if rng is None else rng
    X = (F - F.mean(axis=0)) / (F.std(axis=0) + EPS)
    n_pca = min(config["n_pca"], X.shape[1], X.shape[0])
    if n_pca < X.shape[1]:
        X = sklearn.decomposition.PCA(n_components=n_pca).fit_transform(X)
    states = hmm_states(X, config["hmm_states"], config["hmm_iter"], rng=rng)
    hist = state_histograms(states, config["hmm_states"], config["hist_win"])
    frame_labels = constrained_clustering(
        hist,
        config["n_types"],
        config["min_seg_frames"],
        config["seg_penalty"],
        config["cc_iter"],
        rng=rng,
    )
    bound_idxs = np.flatnonzero(np.diff(frame_labels)) + 1
    bound_idxs = np.unique(np.concatenate(([0], bound_idxs, [len(frame_labels) - 1])))
    labels = frame_labels[bound_idxs[:-1]]
    return bound_idxs, labels
