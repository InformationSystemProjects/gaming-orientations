from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    suite: str
    dataset: str
    outcome: str
    family: str
    feature_set: str
    predictors: tuple[str, ...]
    player_controls: tuple[str, ...] = ()
    controls: tuple[str, ...] = ()
    moderator: Optional[str] = None
    interactions: tuple[tuple[str, str], ...] = ()
    sample_filter: Optional[str] = None
    matched_sample: bool = False
    joint_stages: tuple[str, ...] = ()
    table_id: str = ""
    table_column: str = ""
    evaluation_sets: tuple[str, ...] = ()
    optional: bool = False
    notes: str = ""
    display_name: str = ""
    review_reference: str = ""
    estimation_revision: str = ""
    prior_sd_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Only substantive estimation fields enter the fingerprint. Display labels, manuscript
# locations, release labels, and estimation_revision strings are metadata and do not
# invalidate completed posterior results. A substantive feature-construction change
# must change dataset/feature_set/predictors (or another field below).
_SPEC_IDENTITY_FIELDS = (
    "dataset", "outcome", "family", "feature_set", "predictors",
    "player_controls", "controls", "moderator", "interactions",
    "sample_filter", "matched_sample", "joint_stages",
)

ROUND3_HISTORY_TASKS = {
    "round3_engage_history_common_days", "round3_engage_prior_active_days",
    "round3_engage_prior_activity",
    "round3_counts_only_engage", "round3_counts_only_purchase",
}

ROUND3_RESAMPLE_TASKS = {
    f"round3_resample_{sample}_{model}"
    for sample in (1, 2)
    for model in ("main_engage_full", "main_purchase_full", "se5_hurdle_purchase_full")
}
