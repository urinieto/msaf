#!/usr/bin/python
#
# Copyright (C) Christian Thurau, 2010.
# Licensed under the GNU General Public License (GPL).
# http://www.gnu.org/licenses/gpl.txt
"""PyMF Archetypal Analysis [1]

    AA: class for Archetypal Analysis

[1] Cutler, A. Breiman, L. (1994), "Archetypal Analysis", Technometrics 36(4),
338-347.
"""


import numpy as np
import scipy.optimize

from .nmf import NMF
from .svd import pinv


def simplex_lstsq(A, b):
    """Solve min ||A x - b|| subject to x >= 0 and sum(x) = 1.

    Uses NNLS with an extra, heavily weighted row of ones to enforce the
    sum-to-one constraint.
    """
    w = 1e3 * max(1.0, np.abs(A).max())
    A_aug = np.vstack([A, np.full((1, A.shape[1]), w)])
    x, _ = scipy.optimize.nnls(A_aug, np.append(b, w))
    total = x.sum()
    if total == 0:
        return np.full(A.shape[1], 1.0 / A.shape[1])
    return x / total


__all__ = ["AA"]


class AA(NMF):
    """AA(data, num_bases=4)

    Archetypal Analysis. Factorize a data matrix into two matrices s.t.
    F = | data - W*H | = | data - data*beta*H| is minimal. H and beta
    are restricted to convexity (beta >=0, sum(beta, axis=1) = [1 .. 1]).
    Factorization is solved via an alternating least squares optimization
    using non-negative least squares (scipy.optimize.nnls).

    Parameters
    ----------
    data : array_like, shape (_data_dimension, _num_samples)
        the input data
    num_bases: int, optional
        Number of bases to compute (column rank of W and row rank of H).
        4 (default)


    Attributes
    ----------
    W : "data_dimension x num_bases" matrix of basis vectors
    H : "num bases x num_samples" matrix of coefficients
    beta : "num_bases x num_samples" matrix of basis vector coefficients
        (for constructing W s.t. W = beta * data.T )
    ferr : frobenius norm (after calling .factorize())

    Example
    -------
    Applying AA to some rather stupid data set:

    >>> import numpy as np
    >>> from aa import AA
    >>> data = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])

    Use 2 basis vectors -> W shape(data_dimension, 2).

    >>> aa_mdl = AA(data, num_bases=2)

    Set number of iterations to 5 and start computing the factorization.

    >>> aa_mdl.factorize(niter=5)

    The basis vectors are now stored in aa_mdl.W, the coefficients in aa_mdl.H.
    To compute coefficients for an existing set of basis vectors simply copy W
    to aa_mdl.W, and set compute_w to False:

    >>> data = np.array([[1.5], [1.2]])
    >>> W = np.array([[1.0, 0.0], [0.0, 1.0]])
    >>> aa_mdl = AA(data, num_bases=2)
    >>> aa_mdl.W = W
    >>> aa_mdl.factorize(niter=5, compute_w=False)

    The result is a set of coefficients aa_mdl.H, s.t. data = W * aa_mdl.H.
    """

    def init_h(self):
        self.H = np.random.random((self._num_bases, self._num_samples))
        self.H /= self.H.sum(axis=0)

    def init_w(self):
        self.beta = np.random.random((self._num_bases, self._num_samples))
        self.beta /= self.beta.sum(axis=0)
        self.W = np.dot(self.beta, self.data.T).T
        self.W = np.random.random((self._data_dimension, self._num_bases))

    def update_h(self):
        """Alternating least squares step, update H under the convexity
        constraint."""
        for i in range(self._num_samples):
            self.H[:, i] = simplex_lstsq(self.W, self.data[:, i])

    def update_w(self):
        """Alternating least squares step, update W under the convexity
        constraint."""
        W_hat = np.dot(self.data, pinv(self.H))
        for i in range(self._num_bases):
            self.beta[i, :] = simplex_lstsq(self.data, W_hat[:, i])

        self.W = np.dot(self.beta, self.data.T).T


if __name__ == "__main__":
    import doctest

    doctest.testmod()
