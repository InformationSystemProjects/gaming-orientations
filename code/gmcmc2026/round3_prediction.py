"""Training-only dimensionality and paired 2011 holdout comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler




TASK = "round3_2011_predictive_audit"
TRANSFER_TASK = "round3_2018_predictive_audit"
VARIANTS = ("theory_ac", "tns_pca2", "tns_pca3", "tns_pca90", "raw_behavior_counts")
AUC_MARGIN = .01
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
