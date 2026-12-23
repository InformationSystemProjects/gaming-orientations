from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


REVISION = "R5.46.16-linked-binary-2018"
ACTIONS = ("AchievementMake", "FriendMake", "GuildJoin", "Levelup", "PVE")
SCORES = ("PCA0_7d", "PCA1_7d")
BINARY = ("PCA0_Bi_7d", "PCA1_Bi_7d")
IDS = ["characterid", "date"]


def binary_columns(scores: pd.DataFrame, cutoffs: list[float]) -> pd.DataFrame:
    if not np.isfinite(scores[list(SCORES)].to_numpy()).all():
        raise ValueError("Binary A/C projection has a missing or nonfinite score")
    return pd.DataFrame(scores[list(SCORES)].to_numpy() > np.asarray(cutoffs), columns=BINARY, index=scores.index).astype("int8")


def binary_support(binary: pd.DataFrame, players: pd.Series) -> dict:
    states = binary[BINARY[0]] * 2 + binary[BINARY[1]]
    return {
        "rows": len(binary), "players": int(players.nunique()),
        "positive_rates": {col: float(binary[col].mean()) for col in BINARY},
        "joint_rows": {f"{state:02b}": int(states.eq(state).sum()) for state in range(4)},
        "joint_players": {f"{state:02b}": int(players.loc[states.eq(state)].nunique()) for state in range(4)},
    }


def frozen_cutoffs(scores: pd.DataFrame, native: pd.DataFrame) -> tuple[list[float], list[dict]]:
    """Choose source-only cuts that preserve the existing 2011 binary assignments."""
    thresholds = []
    audit = []
    for col, label in zip(SCORES, BINARY):
        value, target = scores[col].to_numpy(), native[label].to_numpy()
        if not np.isfinite(value).all() or set(np.unique(target)) != {0, 1}:
            raise ValueError(f"Cannot calibrate the frozen {label} on 2011 training data")
        fpr, tpr, boundaries = roc_curve(target, value, drop_intermediate=False)
        rate = float(target.mean())
        prevalence = rate * tpr + (1 - rate) * fpr
        viable = np.flatnonzero(np.isfinite(boundaries) & (prevalence >= .5 * rate) & (prevalence <= 1.5 * rate))
        if len(viable) == 0:
            raise ValueError(f"No source calibration threshold has support for {label}")
        best = max(viable, key=lambda i: (tpr[i] - fpr[i], -abs(prevalence[i] - rate)))
        lower = value[value < boundaries[best]].max()
        cutoff = float(lower + (boundaries[best] - lower) / 2)
        predicted = value > cutoff
        thresholds.append(cutoff)
        audit.append({"indicator": label, "cutoff": cutoff, "native_positive_rate": rate,
                      "projected_positive_rate": float(predicted.mean()), "source_auc": float(roc_auc_score(target, value)),
                      "source_balanced_accuracy": float(balanced_accuracy_score(target, predicted))})
    return thresholds, audit
