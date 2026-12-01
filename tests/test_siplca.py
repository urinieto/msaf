import numpy as np
import numpy.testing as npt

from msaf.algorithms.siplca import config
from msaf.algorithms.siplca import main


def _aba_chroma(n=300, seed=0):
    """Chroma-like features with an A-B-A structure, as (frames x 12)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1, 0], [n // 3, n // 3, n - 2 * (n // 3)])
    # Each section repeats its own 4-frame pattern of notes
    patterns = [[0, 4, 7, 4], [2, 5, 9, 5]]
    F = np.full((n, 12), 0.05)
    for t, lab in enumerate(labels):
        F[t, patterns[lab][t % 4]] += 1
    F += 0.05 * rng.random(F.shape)
    return F, labels


def _log_likelihood(V, W, Z, H):
    R = (Z[:, None, None] * main._shift_conv(W, H)).sum(axis=0)
    Vn = V / V.sum() * V.shape[1]
    return (Vn * np.log(R + 1e-300)).sum()


def test_em_increases_likelihood():
    """Without priors, EM never decreases the likelihood."""
    V = np.random.default_rng(1).random((12, 80)) ** 3
    lls = []
    for niter in [1, 2, 5, 10, 20]:
        W, Z, H = main.siplca(V, 5, 8, niter, 0, 0, rng=np.random.default_rng(0))
        lls.append(_log_likelihood(V, W, Z, H))
    assert np.all(np.diff(lls) >= -1e-9)


def test_sparse_prior_prunes_patterns():
    F, _ = _aba_chroma()
    W, Z, H = main.siplca(F.T, 8, 8, 100, -0.02, 0, rng=np.random.default_rng(0))
    assert 0 < np.sum(Z > 0) < 8
    npt.assert_allclose(Z.sum(), 1)
    npt.assert_allclose(H[Z > 0].sum(axis=1), 1)


def test_keeps_one_pattern():
    """A prior that would discard all the patterns still keeps one."""
    F, _ = _aba_chroma()
    W, Z, H = main.siplca(F.T, 4, 8, 10, -10, -10, rng=np.random.default_rng(0))
    assert np.sum(Z > 0) == 1
    idxs, labels = main.segment(F, dict(config, alpha_z=-10, alpha_h=-10))
    npt.assert_array_equal(idxs, [0, len(F) - 1])
    assert len(labels) == 1


def test_viterbi_labels_penalty():
    C = np.array([[1.0, 1.0, 0.1, 1.0, 1.0], [0.1, 0.1, 1.0, 0.1, 0.1]])
    npt.assert_array_equal(main.viterbi_labels(C, 0), [0, 0, 1, 0, 0])
    npt.assert_array_equal(main.viterbi_labels(C, 10), [0, 0, 0, 0, 0])


def test_segment_aba():
    F, labels = _aba_chroma()
    cfg = dict(config, win=8)
    idxs, est_labels = main.segment(F, cfg, rng=np.random.default_rng(0))
    assert idxs[0] == 0 and idxs[-1] == len(F) - 1
    assert len(idxs) - 1 == len(est_labels)
    # The two section changes are found, within a pattern length
    inner = np.asarray(idxs[1:-1])
    for b in (100, 200):
        assert np.min(np.abs(inner - b)) <= cfg["win"]
    # The first and last sections have the same label, the middle one another
    frame_labels = np.repeat(est_labels, np.diff(idxs))
    assert frame_labels[50] == frame_labels[250] != frame_labels[150]


def test_segment_negative_features():
    """Features with negative values, like the CQT in dB (all negative),
    are made non-negative instead of being clipped to zero."""
    F, _ = _aba_chroma()
    F_db = 20 * np.log10(F / F.max())
    assert F_db.max() <= 0
    cfg = dict(config, win=8)
    idxs, est_labels = main.segment(F_db, cfg, rng=np.random.default_rng(0))
    inner = np.asarray(idxs[1:-1])
    for b in (100, 200):
        assert np.min(np.abs(inner - b)) <= cfg["win"]
    frame_labels = np.repeat(est_labels, np.diff(idxs))
    assert frame_labels[50] == frame_labels[250] != frame_labels[150]
