"""Specifications loaded from tasks/design.json."""
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    outcome: str
    family: str
    predictors: Sequence[str]
    player_controls: Sequence[str]
    controls: Sequence[str]
    sample_filter: Optional[str] = None
