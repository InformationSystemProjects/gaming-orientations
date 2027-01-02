"""Paired holdout comparisons with player-level bootstrap weights."""
import numpy as np

SEED = 20261128


def resampled_auc(y, p, player, weights):
    order = np.argsort(p, kind="stable")
    sorted_p, positive, player = p[order], y[order], player[order]
    tied = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    values = []
    for start in range(0, len(weights), 24):
        w = weights[start:start + 24, player]
        pos = np.add.reduceat(w * positive, tied, axis=1)
        neg = np.add.reduceat(w * (1 - positive), tied, axis=1)
        values.extend((pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1)))
    return np.asarray(values)


def weighted_errors(y, p, player, weights):
    sse = np.bincount(player, weights=(y - p) ** 2)
    n = np.bincount(player, minlength=weights.shape[1])
    return (weights @ sse) / (weights @ n)
