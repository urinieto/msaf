"""Tests of the Correlation Block-Matching algorithm."""
import numpy as np
import numpy.testing as npt
import pytest

from msaf.algorithms.cbm.autosimilarity_computation import (
    get_gamma_std,
    switch_autosimilarity,
)
from msaf.algorithms.cbm.CBM_algorithm import (
    compute_cbm,
    penalty_cost_from_arg,
    possible_segment_start,
)


@pytest.fixture
def bars():
    """Features of 28 bars, with an A-B-A structure of 8, 12, and 8 bars."""
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(2, 12)) * 3
    return centers[np.repeat([0, 1, 0], [8, 12, 8])] + rng.normal(size=(28, 12)) * 0.1


@pytest.mark.parametrize(
    "similarity", ["cosine", "covariance", "autocorrelation", "rbf"]
)
@pytest.mark.parametrize("as_list", [False, True])
def test_autosimilarity(bars, similarity, as_list):
    S = switch_autosimilarity(list(bars) if as_list else bars, similarity)
    assert S.shape == (28, 28)
    npt.assert_allclose(S, S.T, atol=1e-10)
    npt.assert_allclose(np.diag(S), 1)
    # The bars of the same section are more similar
    assert S[:8, 20:].min() > S[:8, 8:20].max()


def test_autosimilarity_values():
    X = np.array([[3.0, 4.0], [4.0, 3.0], [0.0, 0.0]])
    cosine = [[1, 0.96, 0], [0.96, 1, 0], [0, 0, 0]]
    npt.assert_allclose(switch_autosimilarity(X, "cosine"), cosine, atol=1e-9)
    covariance = switch_autosimilarity(X[:2], "covariance", normalize=False)
    npt.assert_allclose(covariance, [[0.5, -0.5], [-0.5, 0.5]])
    rbf = switch_autosimilarity(X[:2], "rbf", gamma=0.5, normalize=False)
    npt.assert_allclose(rbf, [[1, np.exp(-1)], [np.exp(-1), 1]])


def test_wrong_autosimilarity(bars):
    with pytest.raises(ValueError, match="euclidean"):
        switch_autosimilarity(bars, "euclidean")


def test_gamma():
    # Distances: 1, 2, and 3, twice, and three zeros in the diagonal
    X = np.array([[0.0], [1.0], [3.0]])
    gamma = get_gamma_std(X, normalize=False)
    npt.assert_allclose(gamma, 1 / (2 * np.std([1, 2, 3])))
    gamma = get_gamma_std(X, no_diag=False, normalize=False)
    npt.assert_allclose(gamma, 1 / (2 * np.std([1, 2, 3, 1, 2, 3, 0, 0, 0])))


@pytest.mark.parametrize(
    "penalty_func, costs",
    [
        # For segments of 8, 4, 12, 6, and 7 bars
        ("modulo8", [0, 1 / 4, 1 / 4, 1 / 2, 1]),
        ("modulo4", [0, 0, 0, 1 / 2, 1]),
        ("modulo8modulo4", [0, 1 / 4, 1 / 2, 1 / 2, 1]),
        ("target_deviation_8_alpha_half", [0, 2, 2, 2**0.5, 1]),
        ("target_deviation_8_alpha_one", [0, 4, 4, 2, 1]),
        ("target_deviation_8_alpha_two", [0, 16, 16, 4, 1]),
    ],
)
def test_penalties(penalty_func, costs):
    npt.assert_allclose(
        [penalty_cost_from_arg(penalty_func, n) for n in (8, 4, 12, 6, 7)], costs
    )


def test_wrong_penalty():
    with pytest.raises(ValueError, match="modulo5"):
        penalty_cost_from_arg("modulo5", 8)


def test_possible_segment_start():
    assert list(possible_segment_start(5)) == [0, 1, 2, 3, 4]
    assert list(possible_segment_start(5, min_size=2, max_size=3)) == [2, 3]
    assert list(possible_segment_start(2, min_size=2, max_size=3)) == [0]
    assert list(possible_segment_start(1, min_size=2, max_size=3)) == []
    with pytest.raises(ValueError, match="minimal size"):
        possible_segment_start(5, min_size=0)


def test_compute_cbm(bars):
    """The boundaries are where the sections change."""
    S = switch_autosimilarity(bars, "cosine")
    segments, _ = compute_cbm(S, penalty_func="modulo4", bands_number=7)
    assert segments[0][0] == 0 and segments[-1][1] == 27
    assert all(end == start for (_, end), (start, _) in zip(segments, segments[1:]))
    assert {8, 20} <= {start for start, _ in segments}
