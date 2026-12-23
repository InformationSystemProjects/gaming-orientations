from __future__ import annotations

import fnmatch

import json

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import pandas as pd

@dataclass
class DatasetBundle:
    panel: pd.DataFrame
    players: pd.DataFrame
    dataset_name: str
    id_col: str
    date_col: str
    metadata: Dict[str, Any]

def progression_continuous_column_names(config: Mapping[str, Any]) -> Tuple[str, str]:
    analysis = config.get("analysis", {})
    return (
        str(analysis.get("progression_continuous_column", "daily_level_z")),
        str(analysis.get("progression_continuous_squared_column", "daily_level_z_sq")),
    )

def ensure_progression_continuous_columns(
    panel: pd.DataFrame,
    config: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Materialize the continuous progression controls under canonical names.

    R5.10 generated ``progression_level_z`` and ``progression_level_z2`` while
    the model registry requested ``daily_level_z`` and ``daily_level_z_sq``.
    This helper supports both old cached Parquet files and newly prepared data.
    When a cached standardized column is present, it is aliased without changing
    values.  When only a raw progression source is available, the helper uses the
    training mean/scale stored in bundle metadata whenever possible.
    """
    d = panel.copy(deep=False)
    meta = dict(metadata or {})
    analysis = config.get("analysis", {})
    z_col, z_sq_col = progression_continuous_column_names(config)
    legacy_z_aliases = list(dict.fromkeys(
        ["progression_level_z", "daily_level_up2date_z"]
        + list(analysis.get("progression_continuous_aliases", []))
    ))
    legacy_sq_aliases = list(dict.fromkeys(
        ["progression_level_z2", "daily_level_z2", "daily_level_up2date_z_sq"]
        + list(analysis.get("progression_continuous_squared_aliases", []))
    ))
    audit: Dict[str, Any] = {
        "status": "unavailable",
        "canonical_columns": [z_col, z_sq_col],
        "source": None,
        "scale_source": None,
        "generated_columns": [],
    }

    source_z = z_col if z_col in d.columns else first_existing(d.columns, legacy_z_aliases)
    if source_z is not None:
        z_values = pd.to_numeric(d[source_z], errors="coerce")
        fill = float(z_values.median()) if z_values.notna().any() else 0.0
        d[z_col] = z_values.replace([np.inf, -np.inf], np.nan).fillna(fill).astype("float32")
        audit.update({
            "status": "ready",
            "source": source_z,
            "scale_source": "precomputed_standardized_column",
        })
        if source_z != z_col:
            audit["generated_columns"].append(z_col)
    else:
        source_candidates = []
        stored_source = meta.get("progression_source")
        if stored_source:
            source_candidates.append(str(stored_source))
        source_candidates.extend(analysis.get(
            "progression_source_candidates", ["daily_level_up2date", "daily_level"]
        ))
        source = first_existing(d.columns, list(dict.fromkeys(source_candidates)))
        if source is None:
            audit["reason"] = f"No progression source found among {list(dict.fromkeys(source_candidates))}"
            return d, audit

        values = pd.to_numeric(d[source], errors="coerce")
        effective_source = source
        if source == "daily_level" and "daily_level_up2date" not in d.columns:
            id_col = str(config.get("data", {}).get("id_col", "characterid"))
            date_col = str(config.get("data", {}).get("date_col", "date"))
            if id_col in d.columns and date_col in d.columns:
                lookback_rows = int(analysis.get("progression_lookback_rows", 14))
                ordered = d[[id_col, date_col]].copy()
                ordered["_value"] = values
                ordered = ordered.sort_values([id_col, date_col])
                ordered["_lagged_level"] = (
                    ordered.groupby(id_col, sort=False)["_value"]
                    .transform(lambda x: x.rolling(lookback_rows, min_periods=1).max().shift(1))
                )
                values = ordered["_lagged_level"].reindex(d.index)
                effective_source = "daily_level_up2date (derived lazily)"

        values = values.replace([np.inf, -np.inf], np.nan)
        stored_mean = pd.to_numeric(pd.Series([meta.get("progression_mean_from_2011_train")]), errors="coerce").iloc[0]
        stored_scale = pd.to_numeric(pd.Series([meta.get("progression_scale_from_2011_train")]), errors="coerce").iloc[0]
        if np.isfinite(stored_mean) and np.isfinite(stored_scale) and float(stored_scale) > 0:
            mean = float(stored_mean)
            scale = float(stored_scale)
            scale_source = "bundle_metadata_training_scale"
        else:
            mean = float(values.mean()) if values.notna().any() else 0.0
            scale = float(values.std(ddof=0)) if values.notna().any() else 1.0
            if not np.isfinite(scale) or scale <= 0:
                scale = 1.0
            scale_source = "current_dataset_fallback"
        values = values.fillna(mean)
        d[z_col] = ((values - mean) / scale).astype("float32")
        audit.update({
            "status": "ready",
            "source": effective_source,
            "scale_source": scale_source,
            "mean": mean,
            "scale": scale,
            "generated_columns": [z_col],
        })

    source_sq = z_sq_col if z_sq_col in d.columns else first_existing(d.columns, legacy_sq_aliases)
    if source_sq is not None:
        sq_values = pd.to_numeric(d[source_sq], errors="coerce")
        fallback_sq = pd.to_numeric(d[z_col], errors="coerce") ** 2
        d[z_sq_col] = sq_values.replace([np.inf, -np.inf], np.nan).fillna(fallback_sq).astype("float32")
        if source_sq != z_sq_col:
            audit["generated_columns"].append(z_sq_col)
        audit["squared_source"] = source_sq
    else:
        d[z_sq_col] = (pd.to_numeric(d[z_col], errors="coerce") ** 2).astype("float32")
        audit["generated_columns"].append(z_sq_col)
        audit["squared_source"] = f"{z_col} squared"

    # Preserve the R5.10 aliases so existing diagnostics and ad-hoc scripts remain usable.
    if "progression_level_z" not in d.columns:
        d["progression_level_z"] = d[z_col]
    if "progression_level_z2" not in d.columns:
        d["progression_level_z2"] = d[z_sq_col]
    audit["generated_columns"] = sorted(set(audit["generated_columns"]))
    audit["min"] = float(pd.to_numeric(d[z_col], errors="coerce").min())
    audit["max"] = float(pd.to_numeric(d[z_col], errors="coerce").max())
    return d, audit

def match_columns(columns: Sequence[str], patterns: Sequence[str]) -> List[str]:
    selected: List[str] = []
    for pattern in patterns:
        selected.extend([col for col in columns if fnmatch.fnmatch(col, pattern)])
    return list(dict.fromkeys(selected))
