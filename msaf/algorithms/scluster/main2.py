"""Laplacian segmentation."""

# Code source: Brian McFee
# License: ISC

from collections import defaultdict

import librosa
import numpy as np
import scipy
import sklearn.cluster


def num_neighbors(n):
    """Number of nearest neighbors to link in the recurrence matrix of `n`
    frames, as in the original implementation. librosa's default,
    2 * sqrt(n), links too many frames, which tends to merge most of the
    track into one label (#53)."""
    return 1 + int(np.ceil(2 * np.log2(n)))


def compute_laplacian(A_rep, A_loc, config):
    """Normalized Laplacian of the combined recurrence and path graph."""
    # librosa needs the width to be below (n - 1) / 2, which very short
    # tracks (a few seconds) don't allow with the default width
    n = A_rep.shape[1]
    width = max(1, min(config["rec_width"], (n - 1) // 2 - 1))
    R = librosa.segment.recurrence_matrix(
        A_rep,
        k=num_neighbors(n),
        width=width,
        mode="affinity",
        metric="cosine",
        sym=True,
    )

    # Enhance diagonals with a median filter (Equation 2)
    df = librosa.segment.timelag_filter(scipy.ndimage.median_filter)
    Rf = df(R, size=(1, config["rec_smooth"]))

    path_distance = np.sum(np.diff(A_loc, axis=1) ** 2, axis=0)
    sigma = np.median(path_distance)
    path_sim = np.exp(-path_distance / sigma)

    R_path = np.diag(path_sim, k=1) + np.diag(path_sim, k=-1)

    ##########################################################
    # And compute the balanced combination (Equations 6, 7, 9)
    deg_path = np.sum(R_path, axis=1)
    deg_rec = np.sum(Rf, axis=1)

    if deg_rec.any():
        mu = deg_path.dot(deg_path + deg_rec) / np.sum((deg_path + deg_rec) ** 2)
    else:
        # The filter removed all the repetitions. The equation would give all
        # the weight to this empty graph, so only use the path instead.
        mu = 0

    A = mu * Rf + (1 - mu) * R_path

    #####################################################
    # Now let's compute the normalized Laplacian (Eq. 10)
    return scipy.sparse.csgraph.laplacian(A, normed=True)


def spectral_decomposition(L):
    """Eigenpairs of L, sorted by ascending eigenvalue.

    L may be slightly asymmetric (due to the time-lag filter), so we use eig
    instead of eigh. The leading eigenpairs are real.
    """
    evals, evecs = scipy.linalg.eig(L)
    order = np.argsort(evals.real)
    return evals[order].real, evecs[:, order].real


def embed_beats(A_rep, A_loc, config):
    L = compute_laplacian(A_rep, A_loc, config)

    # and its spectral decomposition
    evals, evecs = spectral_decomposition(L)

    # We can clean this up further with a median filter.
    # This can help smooth over small discontinuities
    evecs = scipy.ndimage.median_filter(evecs, size=(config["evec_smooth"], 1))

    return evecs


def num_types(dur, seg_dur, max_k):
    """Number of segment types of a track of `dur` seconds: one more for each
    `seg_dur` seconds, between 2 and `max_k`. Longer tracks tend to have more
    segments, which a fixed number of types misses."""
    return int(np.clip(np.round(1 + dur / seg_dur), 2, max_k))


def merge_short_segments(seg_ids, min_len):
    """Relabels the segments (runs of the same label) shorter than `min_len`
    frames with the label of their longest neighbor, shortest first."""
    seg_ids = np.array(seg_ids)
    while True:
        starts = np.flatnonzero(np.diff(seg_ids, prepend=np.nan) != 0)
        lens = np.diff(np.append(starts, len(seg_ids)))
        if len(starts) < 2 or lens.min() >= min_len:
            return seg_ids
        i = np.argmin(lens)
        if i == 0:
            j = 1
        elif i == len(starts) - 1:
            j = i - 1
        else:
            j = i - 1 if lens[i - 1] >= lens[i + 1] else i + 1
        seg_ids[starts[i] : starts[i] + lens[i]] = seg_ids[starts[j]]


def cluster(evecs, Cnorm, k, in_bound_idxs=None, min_seg=0):
    X = evecs[:, :k] / (Cnorm[:, k - 1 : k] + 1e-5)
    KM = sklearn.cluster.KMeans(n_clusters=k, n_init=50, max_iter=500)
    seg_ids = KM.fit_predict(X)
    if in_bound_idxs is None:
        seg_ids = merge_short_segments(seg_ids, min_seg)

    ###############################################################
    # Locate segment boundaries from the label sequence
    if in_bound_idxs is None:
        bound_beats = 1 + np.flatnonzero(seg_ids[:-1] != seg_ids[1:])

        # Count beats 0 as a boundary
        bound_idxs = librosa.util.fix_frames(bound_beats, x_min=0)
    else:
        bound_idxs = in_bound_idxs

    # Compute the segment label for each boundary
    bound_segs = list(seg_ids[bound_idxs])

    # Tack on the end-time
    bound_idxs = list(np.append(bound_idxs, len(Cnorm) - 1))

    return bound_idxs, bound_segs


def _reindex_labels(ref_int, ref_lab, est_int, est_lab):
    # for each estimated label
    #    find the reference label that is maximally overlaps with

    score_map = defaultdict(int)

    for r_int, r_lab in zip(ref_int, ref_lab):
        for e_int, e_lab in zip(est_int, est_lab):
            score_map[(e_lab, r_lab)] += max(
                0, min(e_int[1], r_int[1]) - max(e_int[0], r_int[0])
            )

    r_taken = set()
    e_map = dict()

    hits = [(score_map[k], k) for k in score_map]
    hits = sorted(hits, reverse=True)

    while hits:
        cand_v, (e_lab, r_lab) = hits.pop(0)
        if r_lab in r_taken or e_lab in e_map:
            continue
        e_map[e_lab] = r_lab
        r_taken.add(r_lab)

    # Anything left over is unused
    unused = set(est_lab) - set(ref_lab)

    for e, u in zip(set(est_lab) - set(e_map.keys()), unused):
        e_map[e] = u

    return [e_map[e] for e in est_lab]


def reindex(hierarchy):
    new_hier = [hierarchy[0]]
    for i in range(1, len(hierarchy)):
        ints, labs = hierarchy[i]
        labs = _reindex_labels(new_hier[i - 1][0], new_hier[i - 1][1], ints, labs)
        new_hier.append((ints, labs))

    return new_hier


def do_segmentation(C, M, config, in_bound_idxs=None, dur=None):
    embedding = embed_beats(C, M, config)
    Cnorm = np.cumsum(embedding**2, axis=1) ** 0.5

    if config["hier"]:
        est_idxs = []
        est_labels = []
        for k in range(1, config["num_layers"] + 1):
            est_idx, est_label = cluster(embedding, Cnorm, k)
            est_idxs.append(est_idx)
            est_labels.append(np.asarray(est_label, dtype=np.int64))

    else:
        k = config["scluster_k"]
        if k is None:
            k = num_types(dur, config["scluster_k_dur"], config["scluster_max_k"])
            k = min(k, len(embedding))
        est_idxs, est_labels = cluster(
            embedding, Cnorm, k, in_bound_idxs, config["scluster_min_seg"]
        )
        est_labels = np.asarray(est_labels, dtype=np.int64)

    return est_idxs, est_labels, Cnorm
