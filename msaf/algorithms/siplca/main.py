"""Shift-Invariant Probabilistic Latent Component Analysis (SI-PLCA).

Implemented from the description in:

    Weiss, R. J., & Bello, J. P. (2011). Unsupervised Discovery of Temporal
    Structure in Music. IEEE Journal of Selected Topics in Signal Processing,
    5(6), 1240-1251.

The features V (dims x frames) are modeled as a mixture of K patterns that can
be shifted in time:

    V(f, t) ~ sum_k z(k) sum_tau w_k(f, tau) h_k(t - tau)

where each pattern w_k spans `win` frames, h_k holds its activations in time,
and z its weight. The parameters are estimated with EM, using sparse Dirichlet
priors on z (to discard unneeded patterns) and on h (to have few activations
per pattern). Each frame is then labeled with the pattern that contributes the
most to its reconstruction, smoothed with a Viterbi decoding that penalizes
label changes.
"""

import numpy as np

EPS = np.finfo(float).eps


def _shift_conv(W, H):
    """Contribution of each pattern to the reconstruction.

    W: (K, F, win), H: (K, T) -> (K, F, T), sum_tau W[k, f, tau] H[k, t - tau].
    """
    K, F, win = W.shape
    T = H.shape[1]
    R = np.zeros((K, F, T))
    for tau in range(min(win, T)):
        R[:, :, tau:] += W[:, :, tau, None] * H[:, None, : T - tau]
    return R


def _dirichlet_map(counts, alpha, axis):
    """MAP estimate of a multinomial with a Dirichlet prior with parameter
    `alpha` + 1 (sparse when `alpha` < 0), normalized along `axis`."""
    counts = np.maximum(counts + alpha, 0)
    total = counts.sum(axis=axis, keepdims=True)
    return counts / np.maximum(total, EPS)


def siplca(V, rank, win, niter, alpha_z, alpha_h, alpha_w=0.0, rng=None):
    """Fits SI-PLCA to the non-negative matrix V (F x T).

    Parameters
    ----------
    V: np.array(F, T)
        Non-negative features.
    rank: int
        Initial number of patterns.
    win: int
        Length of the patterns, in frames.
    niter: int
        Number of EM iterations.
    alpha_z, alpha_h, alpha_w: float
        Dirichlet prior parameters (minus one) for the pattern weights, the
        activations, and the patterns. Negative values make them sparse.
        They are relative to the number of frames for `alpha_z`, and absolute
        for the others.
    rng: np.random.Generator
        Random number generator for the initialization.

    Returns
    -------
    W: np.array(K, F, win)
        Patterns, each one summing to one.
    Z: np.array(K)
        Weights of the patterns, summing to one (zero for discarded ones).
    H: np.array(K, T)
        Activations of the patterns, each one summing to one.
    """
    rng = np.random.default_rng() if rng is None else rng
    F, T = V.shape
    win = max(1, min(win, T))
    V = V / max(V.sum(), EPS) * T  # One unit of mass per frame
    W = rng.random((rank, F, win)) + 1
    W /= W.sum(axis=(1, 2), keepdims=True)
    H = rng.random((rank, T)) + 1
    H /= H.sum(axis=1, keepdims=True)
    Z = np.full(rank, 1.0 / rank)

    for _ in range(niter):
        R_k = Z[:, None, None] * _shift_conv(W, H)
        Q = V / np.maximum(R_k.sum(axis=0), EPS)

        # Expected counts of each parameter given the data (E step)
        cw = np.zeros_like(W)
        ch = np.zeros_like(H)
        for tau in range(win):
            # Q(f, t) at t = s + tau, for activations at time s
            Qs = Q[:, tau:]  # (F, T - tau)
            cw[:, :, tau] = (H[:, None, : T - tau] * Qs[None]).sum(axis=2)
            ch[:, : T - tau] += np.einsum("kf,ft->kt", W[:, :, tau], Qs)
        cw *= W * Z[:, None, None]
        ch *= H * Z[:, None]
        cz = ch.sum(axis=1)

        # MAP estimates with the priors (M step)
        Z = _dirichlet_map(cz, alpha_z * T, axis=0)
        W = _dirichlet_map(cw, alpha_w, axis=(1, 2))
        H = _dirichlet_map(ch, alpha_h, axis=1)
        # Discard the patterns without activations, but always keep the one
        # that explains the most
        Z[H.sum(axis=1) == 0] = 0
        if Z.sum() == 0:
            Z[np.argmax(cz)] = 1
            H[np.argmax(cz)] = np.full(T, 1.0 / T)
        Z /= Z.sum()

    return W, Z, H


def viterbi_labels(C, penalty):
    """Labels each frame with one of the patterns, given their contributions
    C (K x T), maximizing the log contribution of the chosen pattern minus a
    `penalty` for each label change."""
    K, T = C.shape
    logp = np.log(C / np.maximum(C.sum(axis=0, keepdims=True), EPS) + EPS)
    score = logp[:, 0].copy()
    back = np.zeros((K, T), dtype=int)
    for t in range(1, T):
        best = np.argmax(score)
        stay = score
        switch = score[best] - penalty
        back[:, t] = np.where(stay >= switch, np.arange(K), best)
        score = np.maximum(stay, switch) + logp[:, t]
    labels = np.zeros(T, dtype=int)
    labels[-1] = np.argmax(score)
    for t in range(T - 1, 0, -1):
        labels[t - 1] = back[labels[t], t]
    return labels


def segment(F, config, rng=None):
    """Segments the features F (frames x dims) with SI-PLCA.

    Returns
    -------
    bound_idxs: np.array
        Boundaries in frame indices, including the first and last frames.
    labels: np.array
        Label of each segment.
    """
    # PLCA needs non-negative data. Features with negative values (like the
    # CQT in dB, which is all negative, or MFCCs) are shifted so that each
    # dimension is zero at its 25th percentile, and then clipped
    V = F.T
    if V.min() < 0:
        V = np.maximum(V - np.percentile(V, 25, axis=1, keepdims=True), 0)
    W, Z, H = siplca(
        V,
        config["siplca_rank"],
        config["win"],
        config["niter"],
        config["alpha_z"],
        config["alpha_h"],
        rng=rng,
    )
    keep = Z > 0
    contrib = (Z[keep, None, None] * _shift_conv(W[keep], H[keep])).sum(axis=1)
    frame_labels = viterbi_labels(contrib, config["switch_penalty"])

    bound_idxs = np.flatnonzero(np.diff(frame_labels)) + 1
    bound_idxs = np.concatenate(([0], bound_idxs, [len(frame_labels) - 1]))
    bound_idxs = np.unique(bound_idxs)
    labels = frame_labels[bound_idxs[:-1]]
    return bound_idxs, labels
