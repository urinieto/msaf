import numpy as np
import numpy.testing as npt
import scipy.optimize

from msaf import pymf
from msaf.pymf.aa import simplex_lstsq
from msaf.pymf.chnmf import quickhull


def _archetype_data(seed=0, d=12, n=150, k=4):
    """Non-negative data made of convex combinations of k archetypes."""
    rng = np.random.default_rng(seed)
    B = np.abs(rng.normal(size=(d, k)))
    X = B @ rng.dirichlet(np.ones(k), size=n).T
    return X + 0.01 * np.abs(rng.normal(size=(d, n)))


def test_simplex_lstsq():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A = np.abs(rng.normal(size=(rng.integers(3, 20), rng.integers(2, 10))))
        b = np.abs(rng.normal(size=A.shape[0]))
        x = simplex_lstsq(A, b)
        assert x.min() >= 0
        npt.assert_allclose(x.sum(), 1)

        # Same optimum as a general constrained solver
        n = A.shape[1]
        ref = scipy.optimize.minimize(
            lambda y: np.sum((A @ y - b) ** 2),
            np.full(n, 1.0 / n),
            method="SLSQP",
            bounds=[(0, None)] * n,
            constraints={"type": "eq", "fun": lambda y: y.sum() - 1},
            options={"ftol": 1e-12},
        )
        assert np.sum((A @ x - b) ** 2) <= ref.fun + 1e-8


def test_simplex_lstsq_zero_target():
    x = simplex_lstsq(np.ones((3, 4)), np.zeros(3))
    assert x.min() >= 0
    npt.assert_allclose(x.sum(), 1)


def test_aa():
    X = _archetype_data()
    np.random.seed(0)
    mdl = pymf.AA(X, num_bases=4)
    mdl.factorize(niter=20)
    H = np.asarray(mdl.H)
    assert H.min() >= 0
    npt.assert_allclose(H.sum(axis=0), 1)
    assert np.linalg.norm(X - mdl.W @ H) / np.linalg.norm(X) < 0.05


def test_chnmf():
    X = _archetype_data()
    np.random.seed(0)
    mdl = pymf.CHNMF(X, num_bases=4)
    mdl.factorize(niter=20)
    assert np.linalg.norm(X - mdl.W @ mdl.H) / np.linalg.norm(X) < 0.05


def test_nmfals():
    X = _archetype_data()
    np.random.seed(0)
    mdl = pymf.NMFALS(X, num_bases=4)
    mdl.factorize(niter=20)
    assert mdl.W.min() >= 0 and mdl.H.min() >= 0
    assert np.linalg.norm(X - mdl.W @ mdl.H) / np.linalg.norm(X) < 0.05


def test_quickhull():
    rng = np.random.default_rng(0)
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    pts = np.vstack([square, rng.uniform(0.1, 0.9, size=(100, 2))])
    hull = quickhull(pts)
    assert {tuple(p) for p in hull} == {tuple(p) for p in square}

    # Degenerate inputs: collinear and identical points
    line = np.column_stack([np.linspace(0, 1, 50), np.linspace(0, 2, 50)])
    hull = quickhull(line)
    assert len(hull) >= 2 and all(any(np.allclose(h, p) for p in line) for h in hull)
    npt.assert_array_equal(quickhull(np.ones((10, 2))), 1)
