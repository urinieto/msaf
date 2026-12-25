"""Estimates the number of clusters with K-means and the Bayesian Information
Criterion."""

import numpy as np
import scipy.cluster.vq as vq
from scipy.spatial import distance


class XMeans:
    def __init__(self, X):
        self.X = X

    def estimate_K_knee(self, th=0.015, maxK=12):
        """Estimates the K using K-means and BIC, by sweeping various K and
        choosing the optimal BIC."""
        # Sweep K-means
        if self.X.shape[0] < maxK:
            maxK = self.X.shape[0]
        if maxK < 2:
            maxK = 2
        K = np.arange(1, maxK)
        bics = []
        for k in K:
            means, labels = self.run_kmeans(self.X, k)
            bic = self.compute_bic(self.X, means, labels, K=k, R=self.X.shape[0])
            bics.append(bic)
        diff_bics = np.diff(bics)
        finalK = K[-1]

        if len(bics) == 1:
            finalK = 2
        else:
            # Normalize
            bics = np.asarray(bics)
            bics -= bics.min()
            # bics /= bics.max()
            diff_bics -= diff_bics.min()
            # diff_bics /= diff_bics.max()

            # print bics, diff_bics

            # Find optimum K
            for i in range(len(K[:-1])):
                # if bics[i] > diff_bics[i]:
                if diff_bics[i] < th and K[i] != 1:
                    finalK = K[i]
                    break

        return finalK

    def run_kmeans(self, X, K):
        """Runs k-means and returns the labels assigned to the data."""
        wX = vq.whiten(X)
        means, dist = vq.kmeans(wX, K, iter=100)
        labels, dist = vq.vq(wX, means)
        return means, labels

    def compute_bic(self, D, means, labels, K, R):
        """Computes the Bayesian Information Criterion."""
        D = vq.whiten(D)
        Rn = D.shape[0]
        M = D.shape[1]

        if R == K:
            return 1

        # Maximum likelihood estimate (MLE)
        mle_var = 0
        for k in range(len(means)):
            X = D[np.argwhere(labels == k)]
            X = X.reshape((X.shape[0], X.shape[-1]))
            for x in X:
                mle_var += distance.euclidean(x, means[k])
                # print x, means[k], mle_var
        mle_var /= float(R - K)

        # Log-likelihood of the data
        l_D = (
            -Rn / 2.0 * np.log(2 * np.pi)
            - (Rn * M) / 2.0 * np.log(mle_var)
            - (Rn - K) / 2.0
            + Rn * np.log(Rn)
            - Rn * np.log(R)
        )

        # Params of BIC
        p = (K - 1) + M * K + mle_var

        # print "BIC:", l_D, p, R, K

        # Return the bic
        return l_D - p / 2.0 * np.log(R)

    # print "Estimated x-means K:", est_K
    # print "Estimated Knee Point Detection K:", est_K_knee
