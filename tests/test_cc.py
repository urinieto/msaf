import itertools

import numpy as np
import numpy.testing as npt

from msaf.algorithms.cc import config
from msaf.algorithms.cc import main


def _aba_features(n=300, d=12, seed=0):
    """Timbre-like features with an A-B-A structure, as (frames x dims)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1, 0], [n // 3, n // 3, n - 2 * (n // 3)])
    # Each section alternates between its own two "sounds"
    centers = rng.normal(size=(2, 2, d)) * 3
    F = centers[labels, np.arange(n) % 2] + rng.normal(size=(n, d))
    return F, labels


def test_forward_backward_matches_enumeration():
    rng = np.random.default_rng(1)
    T, N = 5, 3
    log_B = np.log(rng.random((T, N))) * 10
    A = rng.random((N, N))
    A /= A.sum(axis=1, keepdims=True)
    pi = rng.random(N)
    pi /= pi.sum()
    gamma, xi = main._forward_backward(log_B, np.log(A), np.log(pi))

    probs = {}
    for s in itertools.product(range(N), repeat=T):
        log_p = np.log(pi[s[0]]) + log_B[0, s[0]]
        log_p += sum(np.log(A[s[t - 1], s[t]]) + log_B[t, s[t]] for t in range(1, T))
        probs[s] = np.exp(log_p)
    total = sum(probs.values())
    exp_gamma = np.zeros((T, N))
    exp_xi = np.zeros((N, N))
    for s, p in probs.items():
        exp_gamma[np.arange(T), s] += p / total
        for t in range(T - 1):
            exp_xi[s[t], s[t + 1]] += p / total
    npt.assert_allclose(gamma, exp_gamma)
    npt.assert_allclose(xi, exp_xi)
    assert tuple(main._viterbi(log_B, np.log(A), np.log(pi))) == max(
        probs, key=probs.get
    )


def test_min_duration_viterbi_is_optimal():
    """Compare with all the possible labelings of short sequences."""

    def total(labels, cost, penalty):
        return cost[np.arange(len(labels)), labels].sum() + penalty * np.sum(
            np.diff(labels) != 0
        )

    def valid(labels, min_dur):
        changes = np.flatnonzero(np.r_[True, np.diff(labels) != 0, True])
        return all(r >= min_dur for r in np.diff(changes)[:-1])

    rng = np.random.default_rng(0)
    for _ in range(100):
        T, K, min_dur = rng.integers(1, 7), rng.integers(1, 4), rng.integers(1, 4)
        cost = rng.random((T, K)) * 3
        penalty = rng.random()
        labels = main._min_duration_viterbi(cost, min_dur, penalty)
        assert valid(labels, min(min_dur, T))
        best = min(
            total(np.array(lab), cost, penalty)
            for lab in itertools.product(range(K), repeat=T)
            if valid(np.array(lab), min_dur)
        )
        npt.assert_allclose(total(labels, cost, penalty), best)


def test_state_histograms():
    states = np.array([0, 0, 1, 2, 2, 2])
    hist = main.state_histograms(states, 3, 3)
    npt.assert_allclose(hist.sum(axis=1), 1)
    npt.assert_allclose(hist[0], [1, 0, 0])  # Only frames 0 and 1
    npt.assert_allclose(hist[2], [1 / 3, 1 / 3, 1 / 3])


def test_segment_aba():
    F, labels = _aba_features()
    cfg = dict(config, n_types=2, hmm_states=8)
    idxs, est_labels = main.segment(F, cfg, rng=np.random.default_rng(0))
    assert idxs[0] == 0 and idxs[-1] == len(F) - 1
    assert len(idxs) - 1 == len(est_labels)
    # Segments are at least min_seg_frames long, except maybe the last one
    assert np.all(np.diff(idxs)[:-1] >= cfg["min_seg_frames"])
    # The two section changes are found, within a histogram window
    inner = np.asarray(idxs[1:-1])
    for b in (100, 200):
        assert np.min(np.abs(inner - b)) <= cfg["hist_win"]
    frame_labels = np.repeat(est_labels, np.diff(idxs))
    assert frame_labels[50] == frame_labels[250] != frame_labels[150]
