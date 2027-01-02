"""Training and holdout design matrices for the reported prediction comparisons."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .data import DatasetBundle
from .specs import ModelSpec


def is_binary(series: pd.Series) -> bool:
    values = set(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
    return len(values) <= 2 and values.issubset({0, 1, 0.0, 1.0})


@dataclass
class DesignTransform:
    predictor_names: List[str]
    predictor_means: Dict[str, float]
    predictor_scales: Dict[str, float]
    player_control_names: List[str]
    player_control_means: Dict[str, float]
    player_control_scales: Dict[str, float]


@dataclass
class PreparedModelData:
    spec: ModelSpec
    frame: pd.DataFrame
    outcome: np.ndarray
    group_index: np.ndarray
    predictor_names: List[str]
    x: np.ndarray
    x_player: np.ndarray
    transform: DesignTransform


def _prepare_player_table(
    bundle: DatasetBundle,
    filtered: pd.DataFrame,
    player_controls: Sequence[str],
) -> pd.DataFrame:
    ids = filtered[[bundle.id_col]].drop_duplicates().copy()
    players = bundle.players.copy()
    missing = [col for col in player_controls if col not in players.columns]
    if missing:
        raise ValueError(f"Missing player-level controls: {missing}")
    players = ids.merge(players, on=bundle.id_col, how="left", validate="one_to_one")
    for col in player_controls:
        players[col] = pd.to_numeric(players[col], errors="coerce")
        players[col] = players[col].fillna(players[col].median())
    players = players.reset_index(drop=True)
    players["_group_index"] = np.arange(len(players), dtype="int32")
    return players


def _fit_transform(
    frame: pd.DataFrame,
    players: pd.DataFrame,
    predictors: Sequence[str],
    player_controls: Sequence[str],
    standardize: bool,
) -> DesignTransform:
    p_means: Dict[str, float] = {}
    p_scales: Dict[str, float] = {}
    for col in predictors:
        values = pd.to_numeric(frame[col], errors="coerce")
        if standardize and not is_binary(values):
            mean = float(values.mean())
            scale = float(values.std(ddof=0))
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0
        else:
            mean, scale = 0.0, 1.0
        p_means[col] = mean
        p_scales[col] = scale

    pc_means: Dict[str, float] = {}
    pc_scales: Dict[str, float] = {}
    for col in player_controls:
        values = pd.to_numeric(players[col], errors="coerce")
        mean = float(values.mean())
        scale = float(values.std(ddof=0)) if standardize and not is_binary(values) else 1.0
        if not np.isfinite(scale) or scale == 0:
            scale = 1.0
        pc_means[col] = mean
        pc_scales[col] = scale

    return DesignTransform(
        predictor_names=list(predictors),
        predictor_means=p_means,
        predictor_scales=p_scales,
        player_control_names=list(player_controls),
        player_control_means=pc_means,
        player_control_scales=pc_scales,
    )


def _apply_transform_matrix(frame: pd.DataFrame, names: Sequence[str], means: Mapping[str, float], scales: Mapping[str, float]) -> np.ndarray:
    if not names:
        return np.zeros((len(frame), 0), dtype=float)
    columns = []
    for col in names:
        if col not in frame.columns:
            raise ValueError(f"Prediction/design frame is missing column {col}")
        values = pd.to_numeric(frame[col], errors="coerce").fillna(means[col]).to_numpy(dtype=float)
        columns.append((values - means[col]) / scales[col])
    return np.column_stack(columns)


def _filter_frame(frame: pd.DataFrame, expression: Optional[str]) -> pd.DataFrame:
    if not expression:
        return frame.copy()
    try:
        return frame.query(expression, engine="python").copy()
    except Exception as exc:
        raise ValueError(f"Invalid sample_filter {expression!r}: {exc}") from exc


def prepare_model_data(
    bundle: DatasetBundle,
    spec: ModelSpec,
    config: Mapping[str, Any],
    transform: Optional[DesignTransform] = None,
) -> PreparedModelData:
    d = bundle.panel
    predictors = list(spec.predictors)
    if not predictors:
        raise ValueError(f"No predictors specified for {spec.model_id}")
    all_predictors = list(dict.fromkeys(predictors + list(spec.controls)))

    missing = [col for col in all_predictors + [spec.outcome] if col not in d.columns]
    if missing:
        raise ValueError(f"Model {spec.model_id} is missing columns: {missing}")

    d = _filter_frame(d, spec.sample_filter)
    d[spec.outcome] = pd.to_numeric(d[spec.outcome], errors="coerce")
    d = d.dropna(subset=[spec.outcome]).copy()
    if d.empty:
        raise ValueError(f"Model {spec.model_id} has no observations after filtering")

    players = _prepare_player_table(bundle, d, spec.player_controls)
    d = d.merge(players[[bundle.id_col, "_group_index"]], on=bundle.id_col, how="inner", validate="many_to_one")

    if transform is None:
        transform = _fit_transform(
            d,
            players,
            all_predictors,
            spec.player_controls,
            bool(config["analysis"]["standardize_continuous_predictors"]),
        )
    x = _apply_transform_matrix(d, transform.predictor_names, transform.predictor_means, transform.predictor_scales)
    x_player = _apply_transform_matrix(
        players,
        transform.player_control_names,
        transform.player_control_means,
        transform.player_control_scales,
    )
    y = d[spec.outcome].to_numpy(dtype=int if spec.family == "bernoulli" else float)

    return PreparedModelData(
        spec=spec,
        frame=d,
        outcome=y,
        group_index=d["_group_index"].to_numpy(dtype="int32"),
        predictor_names=transform.predictor_names,
        x=x,
        x_player=x_player,
        transform=transform,
    )
