#!/usr/bin/env python3
"""
Build the theory-neutral SE.1 benchmark features on Server 2.

Primary output
--------------
process/2025/d2026R3.csv
    A copy of dwithLevel20q.csv with additional all-consequent rule features
    and data-driven PCA scores. The input file is never overwritten.

The script is intentionally stage-based and resumable. It first reuses existing
intermediate files whenever possible:

1. process/2025/user_day_rule_counts.csv          (preferred)
2. process/2025/session_rule_count.csv            (aggregate only)
3. process/2025/seq_encode.csv + rules.xlsx       (rebuild only if necessary)

It does NOT rerun TNS/SPMF rule mining.

The data-driven benchmark is theory-neutral in the following sense:
- every non-technical rule consequent is admitted as a candidate feature;
- no Agentic/Communal labels or loadings are used;
- dimensionality is selected by parallel analysis on the training-player sample;
- the PCA transform is fitted on the training-player sample only;
- all predictors are lagged over the prior seven calendar days, excluding today.

Dependencies: numpy, pandas, scikit-learn, openpyxl (only when rules.xlsx is used).
PyArrow is optional; when unavailable, cached intermediates are stored as CSV.GZ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


SCRIPT_VERSION = "2026.03-SE1-server2-v1.1"
DEFAULT_TECHNICAL_CONSEQUENTS = ("Login", "Logout")
DEFAULT_MAJOR_ACTIONS = (
    "PVE",
    "SkillChange",
    "FriendMake",
    "Trade",
    "PVP",
    "GuildJoin",
    "Levelup",
    "AchievementMake",
    "QuestComplete",
)


@dataclass
class BuildConfig:
    project_root: str
    rule_input_dir: str  # V3: versioned Server-1 rule/count source
    panel_path: str
    output_panel_path: str
    work_dir: str
    output_dir: str
    id_col: str = "characterid"
    panel_date_col: str = "date"
    rule_date_col: str = "day"
    lag_days: int = 7
    train_players: int = 10000
    random_seed: int = 124
    chunksize: int = 200_000
    pa_iterations: int = 100
    pa_quantile: float = 0.95
    pa_max_rows: int = 100_000
    max_components: int = 12
    pca_max_rows: int = 500_000
    min_nonzero_rows: int = 50
    min_nonzero_rate: float = 0.0001
    winsor_quantile: float = 0.999
    max_rules_per_consequent: int = 50
    rule_weight: str = "confidence"
    exclude_consequents: Tuple[str, ...] = DEFAULT_TECHNICAL_CONSEQUENTS
    expected_major_actions: Tuple[str, ...] = DEFAULT_MAJOR_ACTIONS
    min_expected_coverage: float = 0.60
    force_rebuild_counts: bool = False
    overwrite_output: bool = False
    replace_existing_benchmark_columns: bool = True
    stop_after: str = "merge"


@dataclass
class RuleFeatureSource:
    source_type: str
    source_path: str
    n_rows: int
    n_consequents: int
    consequents: List[str]
    coverage_rate: float
    missing_expected_actions: List[str]
    notes: List[str]


@dataclass
class PCAArtifacts:
    feature_names: List[str]
    raw_feature_names: List[str]
    selected_components: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    winsor_caps: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray
    observed_eigenvalues: np.ndarray
    random_threshold: np.ndarray
    train_player_ids: List[str]
    train_rows: int
    pca_fit_rows: int
    pa_rows: int


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def setup_logging(log_path: Path) -> None:
    """Configure logging idempotently, including on Python 3.7.

    ``logging.basicConfig(force=...)`` is available only in Python 3.8+.
    Server 2 may run an older Anaconda/Python build, so existing root
    handlers are removed and closed explicitly before reconfiguration.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)


def canonical_id(series: pd.Series) -> pd.Series:
    """Normalize IDs without converting large integer identifiers through float."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return s


def canonical_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def safe_name(value: object) -> str:
    raw = str(value).strip()
    base = re.sub(r"[^0-9A-Za-z]+", "_", raw).strip("_")
    if not base:
        base = "unnamed"
    if base[0].isdigit():
        base = "A_" + base
    return base


def make_unique_safe_names(values: Sequence[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    used: Dict[str, str] = {}
    for value in values:
        candidate = safe_name(value)
        key = candidate.casefold()
        if key in used and used[key] != value:
            suffix = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
            candidate = f"{candidate}_{suffix}"
            key = candidate.casefold()
        used[key] = value
        result[value] = candidate
    return result


def atomic_replace(temp_path: Path, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_path, final_path)


def file_signature(path: Path) -> Dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_time": float(stat.st_mtime),
    }


def resolve(root: Path, path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else root / path


def cache_write(frame: pd.DataFrame, stem: Path) -> Path:
    """Use parquet when available; otherwise write compressed CSV."""
    parquet_path = stem.with_suffix(".parquet")
    try:
        frame.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception as exc:  # pyarrow/fastparquet may be absent
        logging.warning("Parquet cache unavailable (%s); using CSV.GZ.", exc)
        csv_path = stem.with_suffix(".csv.gz")
        frame.to_csv(csv_path, index=False, compression="gzip")
        return csv_path


def cache_read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def first_existing(paths: Sequence[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def read_panel_keys(panel_path: Path, id_col: str, date_candidates: Sequence[str]) -> Tuple[pd.DataFrame, str]:
    header = pd.read_csv(panel_path, nrows=0).columns.tolist()
    if id_col not in header:
        raise ValueError(f"Panel does not contain ID column '{id_col}': {panel_path}")
    date_col = next((c for c in date_candidates if c in header), None)
    if date_col is None:
        raise ValueError(f"Panel does not contain any date column in {list(date_candidates)}")
    keys = pd.read_csv(panel_path, usecols=[id_col, date_col], dtype={id_col: "string"}, low_memory=False)
    keys[id_col] = canonical_id(keys[id_col])
    keys[date_col] = canonical_date(keys[date_col])
    bad = int(keys[date_col].isna().sum())
    if bad:
        logging.warning("Panel has %s rows with unparseable dates; these rows receive zero benchmark features.", bad)
    keys = keys.dropna(subset=[id_col, date_col]).rename(columns={date_col: "__date"})
    duplicate_count = int(keys.duplicated([id_col, "__date"]).sum())
    if duplicate_count:
        logging.warning("Panel has %s duplicate player-date keys; benchmark features will repeat for them.", duplicate_count)
    unique_keys = keys.drop_duplicates([id_col, "__date"]).sort_values([id_col, "__date"]).reset_index(drop=True)
    return unique_keys, date_col


# ---------------------------------------------------------------------------
# Rule-feature source discovery and construction
# ---------------------------------------------------------------------------


def normalize_wide_rule_counts(
    path: Path,
    *,
    id_col: str,
    rule_date_col: str,
    exclude_consequents: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    logging.info("Reading existing user-day rule count matrix: %s", path)
    frame = pd.read_csv(path, low_memory=False, dtype={id_col: "string"})
    date_col = rule_date_col if rule_date_col in frame.columns else ("date" if "date" in frame.columns else None)
    if id_col not in frame.columns or date_col is None:
        raise ValueError(f"Wide rule-count file must contain {id_col} and {rule_date_col}/date")
    frame[id_col] = canonical_id(frame[id_col])
    frame[date_col] = canonical_date(frame[date_col])
    frame = frame.dropna(subset=[id_col, date_col]).rename(columns={date_col: "__date"})

    excluded = {x.casefold() for x in exclude_consequents}
    candidate_cols = [
        c for c in frame.columns
        if c not in {id_col, "__date"} and c.casefold() not in excluded
    ]
    if not candidate_cols:
        raise ValueError("Existing user-day rule count matrix has no non-technical consequent columns")

    for col in candidate_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    frame = frame.groupby([id_col, "__date"], as_index=False)[candidate_cols].sum()
    return frame, candidate_cols


def aggregate_session_rule_counts_sqlite(
    path: Path,
    *,
    id_col: str,
    rule_date_col: str,
    work_dir: Path,
    chunksize: int,
    exclude_consequents: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Aggregate a potentially large session-level long table with bounded memory."""
    logging.info("Aggregating existing session-level rule counts: %s", path)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    date_col = rule_date_col if rule_date_col in header else ("date" if "date" in header else None)
    count_col = "count" if "count" in header else ("total" if "total" in header else None)
    required = [id_col, date_col, "consequent", count_col]
    if any(x is None or x not in header for x in required):
        raise ValueError(f"Session rule file lacks required columns. Found: {header}")

    db_path = work_dir / "session_rule_aggregation.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute(
            "CREATE TABLE counts (characterid TEXT, day TEXT, consequent TEXT, value REAL)"
        )
        excluded = {x.casefold() for x in exclude_consequents}
        usecols = [id_col, date_col, "consequent", count_col]
        total = 0
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, dtype={id_col: "string"}, low_memory=False):
            chunk[id_col] = canonical_id(chunk[id_col])
            chunk[date_col] = canonical_date(chunk[date_col])
            chunk["consequent"] = chunk["consequent"].astype("string").str.strip()
            chunk[count_col] = pd.to_numeric(chunk[count_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            chunk = chunk.dropna(subset=[id_col, date_col, "consequent"])
            chunk = chunk[~chunk["consequent"].str.casefold().isin(excluded)]
            if chunk.empty:
                continue
            chunk = chunk.rename(columns={id_col: "characterid", date_col: "day", count_col: "value"})
            chunk["day"] = chunk["day"].dt.strftime("%Y-%m-%d")
            chunk[["characterid", "day", "consequent", "value"]].to_sql(
                "counts", conn, if_exists="append", index=False, method="multi", chunksize=10_000
            )
            total += len(chunk)
            logging.info("Loaded %s session-rule rows into aggregation database", f"{total:,}")
        conn.execute("CREATE INDEX idx_counts_keys ON counts(characterid, day, consequent)")
        conn.commit()
        query = (
            "SELECT characterid, day, consequent, SUM(value) AS value "
            "FROM counts GROUP BY characterid, day, consequent"
        )
        long = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    if long.empty:
        raise ValueError("Session rule count aggregation produced no rows")
    long["day"] = canonical_date(long["day"])
    consequents = sorted(long["consequent"].dropna().astype(str).unique().tolist())
    wide = long.pivot_table(
        index=["characterid", "day"], columns="consequent", values="value", aggfunc="sum", fill_value=0.0
    ).reset_index().rename(columns={"characterid": id_col, "day": "__date"})
    wide.columns.name = None
    return wide, consequents


def parse_rule_tokens(cell: object) -> Tuple[str, ...]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return tuple()
    if isinstance(cell, (list, tuple)):
        values = cell
    else:
        values = str(cell).split(",")
    return tuple(str(x).strip() for x in values if str(x).strip())


def load_rules_for_rebuild(
    rules_path: Path,
    *,
    exclude_consequents: Sequence[str],
    max_rules_per_consequent: int,
    weight_mode: str,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, ...], List[Tuple[str, float]]], Dict[str, List[Tuple[str, float]]]]:
    logging.info("Reading rule metadata for fallback reconstruction: %s", rules_path)
    rules = pd.read_excel(rules_path) if rules_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(rules_path)
    lower = {str(c).casefold(): c for c in rules.columns}
    needed = ["antecedent", "consequent", "sup", "conf"]
    missing = [c for c in needed if c not in lower]
    if missing:
        raise ValueError(f"Rule metadata lacks columns: {missing}")
    rules = rules.rename(columns={lower[c]: c for c in needed})
    rules["sup"] = pd.to_numeric(rules["sup"], errors="coerce")
    rules["conf"] = pd.to_numeric(rules["conf"], errors="coerce")
    rules = rules.dropna(subset=["antecedent", "consequent", "sup", "conf"]).copy()
    rules["consequent"] = rules["consequent"].astype(str).str.strip()
    excluded = {x.casefold() for x in exclude_consequents}
    rules = rules[~rules["consequent"].str.casefold().isin(excluded)].copy()
    rules = rules.sort_values(["consequent", "sup", "conf"], ascending=[True, False, False])
    if max_rules_per_consequent > 0:
        rules = rules.groupby("consequent", group_keys=False).head(max_rules_per_consequent).copy()

    rules["ante_tokens"] = rules["antecedent"].map(parse_rule_tokens)
    rules["cons_tokens"] = rules["consequent"].map(parse_rule_tokens)
    rules = rules[rules["ante_tokens"].map(len) > 0].copy()

    pattern_map: Dict[Tuple[str, ...], List[Tuple[str, float]]] = defaultdict(list)
    self_map: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for row in rules.itertuples(index=False):
        ante = tuple(row.ante_tokens)
        cons_tokens = tuple(row.cons_tokens)
        consequent = str(row.consequent)
        if weight_mode == "support":
            weight = float(row.sup)
        elif weight_mode == "support_x_confidence":
            weight = float(row.sup) * float(row.conf)
        elif weight_mode == "unit":
            weight = 1.0
        else:
            weight = float(row.conf)
        if len(ante) == 1 and len(cons_tokens) == 1 and ante[0] == cons_tokens[0]:
            self_map[ante[0]].append((consequent, weight))
        else:
            pattern = ante + cons_tokens
            pattern_map[pattern].append((consequent, weight))
    return rules, pattern_map, self_map


def count_patterns_in_actions(
    actions: Sequence[str],
    pattern_by_first: Mapping[str, Mapping[int, Mapping[Tuple[str, ...], List[Tuple[str, float]]]]],
    self_map: Mapping[str, List[Tuple[str, float]]],
) -> Dict[str, float]:
    """Count contiguous rule occurrences; intended only as a fallback when cached counts are absent."""
    output: Dict[str, float] = defaultdict(float)
    if not actions:
        return output
    token_counts: Dict[str, int] = defaultdict(int)
    for token in actions:
        token_counts[token] += 1
    for token, mappings in self_map.items():
        n = token_counts.get(token, 0)
        if n:
            for consequent, weight in mappings:
                output[consequent] += n * weight

    n_actions = len(actions)
    for start, first in enumerate(actions):
        by_length = pattern_by_first.get(first)
        if not by_length:
            continue
        for length, patterns in by_length.items():
            if start + length > n_actions:
                continue
            key = tuple(actions[start : start + length])
            hits = patterns.get(key)
            if hits:
                for consequent, weight in hits:
                    output[consequent] += weight
    return output


def rebuild_counts_from_sequences(
    seq_path: Path,
    rules_path: Path,
    *,
    id_col: str,
    rule_date_col: str,
    work_dir: Path,
    chunksize: int,
    exclude_consequents: Sequence[str],
    max_rules_per_consequent: int,
    weight_mode: str,
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    logging.warning(
        "No reusable rule-count intermediate was found. Reconstructing counts from seq_encode.csv; "
        "TNS/SPMF itself is NOT rerun."
    )
    rules, pattern_map, self_map = load_rules_for_rebuild(
        rules_path,
        exclude_consequents=exclude_consequents,
        max_rules_per_consequent=max_rules_per_consequent,
        weight_mode=weight_mode,
    )
    pattern_by_first: Dict[str, Dict[int, Dict[Tuple[str, ...], List[Tuple[str, float]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for pattern, hits in pattern_map.items():
        if not pattern:
            continue
        pattern_by_first[pattern[0]][len(pattern)][pattern] = hits

    header = pd.read_csv(seq_path, nrows=0).columns.tolist()
    date_col = rule_date_col if rule_date_col in header else ("date" if "date" in header else None)
    if id_col not in header or date_col is None or "actions_str" not in header:
        raise ValueError(f"seq_encode.csv must contain {id_col}, day/date, and actions_str")

    db_path = work_dir / "sequence_rule_rebuild.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("CREATE TABLE counts (characterid TEXT, day TEXT, consequent TEXT, value REAL)")
        usecols = [id_col, date_col, "actions_str"]
        processed = 0
        for chunk in pd.read_csv(seq_path, usecols=usecols, chunksize=chunksize, dtype={id_col: "string"}, low_memory=False):
            chunk[id_col] = canonical_id(chunk[id_col])
            chunk[date_col] = canonical_date(chunk[date_col])
            chunk = chunk.dropna(subset=[id_col, date_col])
            records: List[Tuple[str, str, str, float]] = []
            for row in chunk.itertuples(index=False, name=None):
                cid, day, actions_str = row
                actions = str(actions_str).split() if pd.notna(actions_str) else []
                scores = count_patterns_in_actions(actions, pattern_by_first, self_map)
                day_text = pd.Timestamp(day).strftime("%Y-%m-%d")
                records.extend((str(cid), day_text, cons, float(value)) for cons, value in scores.items() if value != 0)
            if records:
                conn.executemany("INSERT INTO counts VALUES (?, ?, ?, ?)", records)
                conn.commit()
            processed += len(chunk)
            logging.info("Fallback reconstruction processed %s sequence rows", f"{processed:,}")
        conn.execute("CREATE INDEX idx_rebuilt_keys ON counts(characterid, day, consequent)")
        conn.commit()
        long = pd.read_sql_query(
            "SELECT characterid, day, consequent, SUM(value) AS value "
            "FROM counts GROUP BY characterid, day, consequent",
            conn,
        )
    finally:
        conn.close()
    if long.empty:
        raise ValueError("Fallback sequence reconstruction produced no rule counts")
    long["day"] = canonical_date(long["day"])
    consequents = sorted(long["consequent"].astype(str).unique().tolist())
    wide = long.pivot_table(
        index=["characterid", "day"], columns="consequent", values="value", aggfunc="sum", fill_value=0.0
    ).reset_index().rename(columns={"characterid": id_col, "day": "__date"})
    wide.columns.name = None
    return wide, consequents, rules


def assess_coverage(consequents: Sequence[str], expected_actions: Sequence[str]) -> Tuple[float, List[str]]:
    present = {x.casefold() for x in consequents}
    missing = [x for x in expected_actions if x.casefold() not in present]
    rate = 1.0 - len(missing) / max(len(expected_actions), 1)
    return float(rate), missing


def load_or_build_rule_counts(cfg: BuildConfig, root: Path, work_dir: Path) -> Tuple[pd.DataFrame, RuleFeatureSource]:
    process_dir = resolve(root, cfg.rule_input_dir)
    wide_candidates = [
        process_dir / "user_day_rule_counts_all_consequents.csv",
        process_dir / "user_day_rule_counts.csv",
        process_dir / "rule_features_all_consequents.csv",
        process_dir / "rule_features_all_consequents.parquet",
    ]
    session_candidates = [
        process_dir / "session_rule_count_all_consequents.csv",
        process_dir / "session_rule_count.csv",
    ]
    seq_candidates = [process_dir / "seq_encode.csv"]
    rules_candidates = [process_dir / "rules.xlsx", process_dir / "rules.csv"]

    notes: List[str] = []
    if not cfg.force_rebuild_counts:
        wide_path = first_existing(wide_candidates)
        session_path_available = first_existing(session_candidates)
        # The legacy aggregate_rule_counts_by_consequent() in process-v2.py
        # casts confidence-weighted values to int. When both the generic legacy
        # wide file and the session-level source exist, prefer the session file
        # to preserve fractional weights. A specifically named all-consequent
        # wide file remains the preferred source.
        if (
            wide_path is not None
            and wide_path.name == "user_day_rule_counts.csv"
            and session_path_available is not None
        ):
            notes.append(
                "Skipped legacy user_day_rule_counts.csv because session_rule_count.csv was available; "
                "this avoids the integer truncation in the earlier aggregation function."
            )
            logging.info(notes[-1])
            wide_path = None
        if wide_path is not None:
            if wide_path.suffix.lower() == ".parquet":
                raw = pd.read_parquet(wide_path)
                temp_csv = work_dir / "_wide_rule_counts_from_parquet.csv"
                raw.to_csv(temp_csv, index=False)
                frame, consequents = normalize_wide_rule_counts(
                    temp_csv,
                    id_col=cfg.id_col,
                    rule_date_col=cfg.rule_date_col,
                    exclude_consequents=cfg.exclude_consequents,
                )
            else:
                frame, consequents = normalize_wide_rule_counts(
                    wide_path,
                    id_col=cfg.id_col,
                    rule_date_col=cfg.rule_date_col,
                    exclude_consequents=cfg.exclude_consequents,
                )
            coverage, missing = assess_coverage(consequents, cfg.expected_major_actions)
            if coverage >= cfg.min_expected_coverage:
                source = RuleFeatureSource(
                    "user_day_rule_counts",
                    str(wide_path),
                    len(frame),
                    len(consequents),
                    sorted(consequents),
                    coverage,
                    missing,
                    notes,
                )
                return frame, source
            notes.append(
                f"Existing wide rule counts covered only {coverage:.1%} of expected major actions; attempted a fuller source."
            )
            logging.warning(notes[-1])

        session_path = session_path_available
        if session_path is not None:
            frame, consequents = aggregate_session_rule_counts_sqlite(
                session_path,
                id_col=cfg.id_col,
                rule_date_col=cfg.rule_date_col,
                work_dir=work_dir,
                chunksize=cfg.chunksize,
                exclude_consequents=cfg.exclude_consequents,
            )
            coverage, missing = assess_coverage(consequents, cfg.expected_major_actions)
            source = RuleFeatureSource(
                "session_rule_count",
                str(session_path),
                len(frame),
                len(consequents),
                sorted(consequents),
                coverage,
                missing,
                notes,
            )
            if coverage < cfg.min_expected_coverage:
                logging.warning(
                    "Session-level rule counts cover only %.1f%% of expected major actions; continuing because this is the fullest reusable source.",
                    100 * coverage,
                )
            return frame, source

    seq_path = first_existing(seq_candidates)
    rules_path = first_existing(rules_candidates)
    if seq_path is None or rules_path is None:
        searched = [str(p) for p in wide_candidates + session_candidates + seq_candidates + rules_candidates]
        raise FileNotFoundError(
            "Could not construct the all-consequent benchmark. Provide one of the reusable count files, "
            "or both seq_encode.csv and rules.xlsx. Searched:\n" + "\n".join(searched)
        )
    frame, consequents, selected_rules = rebuild_counts_from_sequences(
        seq_path,
        rules_path,
        id_col=cfg.id_col,
        rule_date_col=cfg.rule_date_col,
        work_dir=work_dir,
        chunksize=cfg.chunksize,
        exclude_consequents=cfg.exclude_consequents,
        max_rules_per_consequent=cfg.max_rules_per_consequent,
        weight_mode=cfg.rule_weight,
    )
    selected_rules.to_csv(work_dir / "selected_rules_for_rebuild.csv", index=False)
    coverage, missing = assess_coverage(consequents, cfg.expected_major_actions)
    source = RuleFeatureSource(
        "reconstructed_from_seq_encode",
        f"{seq_path} + {rules_path}",
        len(frame),
        len(consequents),
        sorted(consequents),
        coverage,
        missing,
        notes,
    )
    return frame, source


# ---------------------------------------------------------------------------
# Seven-day lag construction
# ---------------------------------------------------------------------------


def exact_prior_calendar_sum(days: np.ndarray, values: np.ndarray, lag_days: int) -> np.ndarray:
    """Sum rows in [day-lag_days, day), allowing irregular dates without leakage."""
    if len(days) == 0:
        return np.zeros_like(values, dtype=np.float64)
    day_numbers = days.astype("datetime64[D]").astype(np.int64)
    left = np.searchsorted(day_numbers, day_numbers - int(lag_days), side="left")
    cumulative = np.vstack([np.zeros((1, values.shape[1]), dtype=np.float64), np.cumsum(values, axis=0)])
    row_index = np.arange(len(days), dtype=np.int64)
    return cumulative[row_index] - cumulative[left]


def build_lagged_rule_features(
    panel_keys: pd.DataFrame,
    rule_counts: pd.DataFrame,
    *,
    id_col: str,
    lag_days: int,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    raw_cols = [c for c in rule_counts.columns if c not in {id_col, "__date"}]
    if not raw_cols:
        raise ValueError("No rule-consequent columns are available")
    names = make_unique_safe_names(raw_cols)
    renamed = {col: f"rule__{names[col]}_lag{lag_days}" for col in raw_cols}

    counts = rule_counts[[id_col, "__date"] + raw_cols].copy()
    counts[id_col] = canonical_id(counts[id_col])
    counts["__date"] = canonical_date(counts["__date"])
    for col in raw_cols:
        counts[col] = pd.to_numeric(counts[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    counts = counts.groupby([id_col, "__date"], as_index=False)[raw_cols].sum()

    merged = panel_keys.merge(counts, on=[id_col, "__date"], how="left", validate="one_to_one")
    merged[raw_cols] = merged[raw_cols].fillna(0.0)
    merged = merged.sort_values([id_col, "__date"]).reset_index(drop=True)

    output_values = np.zeros((len(merged), len(raw_cols)), dtype=np.float32)
    group_indices = merged.groupby(id_col, sort=False).indices
    for group_no, indices in enumerate(group_indices.values(), start=1):
        idx = np.asarray(indices, dtype=np.int64)
        group = merged.iloc[idx]
        days = group["__date"].to_numpy(dtype="datetime64[ns]")
        values = group[raw_cols].to_numpy(dtype=np.float64)
        output_values[idx] = exact_prior_calendar_sum(days, values, lag_days).astype(np.float32)
        if group_no % 2000 == 0:
            logging.info("Constructed exact lag features for %s players", f"{group_no:,}")

    out = merged[[id_col, "__date"]].copy()
    for j, col in enumerate(raw_cols):
        out[renamed[col]] = output_values[:, j]
    return out, renamed


# ---------------------------------------------------------------------------
# Training-only parallel analysis and PCA
# ---------------------------------------------------------------------------


def select_train_ids(panel_keys: pd.DataFrame, *, id_col: str, n_players: int, seed: int) -> List[str]:
    ids = np.asarray(pd.unique(panel_keys[id_col].dropna().astype(str)))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)
    if n_players <= 0 or n_players >= len(shuffled):
        chosen = shuffled
    else:
        chosen = shuffled[:n_players]
    return [str(x) for x in chosen]


def filter_candidate_features(
    train: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    min_nonzero_rows: int,
    min_nonzero_rate: float,
) -> Tuple[List[str], pd.DataFrame]:
    rows = []
    kept: List[str] = []
    n = len(train)
    threshold = max(int(min_nonzero_rows), int(math.ceil(min_nonzero_rate * max(n, 1))))
    for col in feature_cols:
        values = pd.to_numeric(train[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        nonzero = int(np.count_nonzero(values))
        variance = float(np.nanvar(values))
        reason = "kept"
        if nonzero < threshold:
            reason = f"nonzero<{threshold}"
        elif not np.isfinite(variance) or variance <= 1e-12:
            reason = "zero_or_invalid_variance"
        else:
            kept.append(col)
        rows.append(
            {
                "feature": col,
                "nonzero_rows": nonzero,
                "nonzero_rate": nonzero / max(n, 1),
                "variance": variance,
                "status": reason,
            }
        )
    return kept, pd.DataFrame(rows)


def prepare_numeric_matrix(frame: pd.DataFrame, features: Sequence[str], caps: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    x = frame[list(features)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    array = np.clip(x.to_numpy(dtype=np.float64), 0.0, None)
    transformed = np.log1p(array)
    if caps is None:
        caps = np.full(transformed.shape[1], np.inf, dtype=np.float64)
    transformed = np.minimum(transformed, caps)
    return transformed, caps


def parallel_analysis(
    z: np.ndarray,
    *,
    iterations: int,
    quantile: float,
    max_components: int,
    seed: int,
) -> Tuple[int, np.ndarray, np.ndarray]:
    n_components = min(max_components, z.shape[1], max(z.shape[0] - 1, 1))
    if n_components < 1:
        raise ValueError("Parallel analysis requires at least two rows and one feature")
    observed_model = PCA(n_components=n_components, svd_solver="randomized", random_state=seed).fit(z)
    observed = observed_model.explained_variance_
    rng = np.random.default_rng(seed)
    random_eigs = np.empty((iterations, n_components), dtype=np.float64)
    permuted = np.empty_like(z)
    for i in range(iterations):
        for j in range(z.shape[1]):
            permuted[:, j] = rng.permutation(z[:, j])
        random_eigs[i] = PCA(
            n_components=n_components,
            svd_solver="randomized",
            random_state=seed + i + 1,
        ).fit(permuted).explained_variance_
        if (i + 1) % max(10, iterations // 10) == 0:
            logging.info("Parallel analysis iteration %s/%s", i + 1, iterations)
    threshold = np.quantile(random_eigs, quantile, axis=0)
    selected = int(np.sum(observed > threshold))
    selected = max(1, min(selected, n_components))
    return selected, observed, threshold


def deterministic_component_signs(components: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    components = components.copy()
    scores = scores.copy()
    for k in range(components.shape[0]):
        anchor = int(np.argmax(np.abs(components[k])))
        if components[k, anchor] < 0:
            components[k] *= -1
            scores[:, k] *= -1
    return components, scores


def fit_and_score_pca(
    lagged: pd.DataFrame,
    *,
    cfg: BuildConfig,
    train_ids: Sequence[str],
    work_dir: Path,
) -> Tuple[pd.DataFrame, PCAArtifacts, pd.DataFrame]:
    feature_cols = [c for c in lagged.columns if c.startswith("rule__")]
    train_mask = lagged[cfg.id_col].isin(set(train_ids))
    train = lagged.loc[train_mask, [cfg.id_col, "__date"] + feature_cols].copy()
    if train.empty:
        raise ValueError("Training-player selection produced zero rows")

    kept, screening = filter_candidate_features(
        train,
        feature_cols,
        min_nonzero_rows=cfg.min_nonzero_rows,
        min_nonzero_rate=cfg.min_nonzero_rate,
    )
    screening.to_csv(work_dir / "feature_screening.csv", index=False)
    if not kept:
        raise ValueError("All candidate rule features were removed during generic variance/prevalence screening")

    rng = np.random.default_rng(cfg.random_seed)
    if len(train) > cfg.pa_max_rows:
        pa_idx = rng.choice(len(train), size=cfg.pa_max_rows, replace=False)
        pa_frame = train.iloc[np.sort(pa_idx)]
    else:
        pa_frame = train

    pa_raw, _ = prepare_numeric_matrix(pa_frame, kept)
    caps = np.quantile(pa_raw, cfg.winsor_quantile, axis=0)
    caps = np.where(np.isfinite(caps), caps, np.inf)
    pa_raw = np.minimum(pa_raw, caps)
    pa_scaler = StandardScaler().fit(pa_raw)
    pa_z = pa_scaler.transform(pa_raw)
    selected, observed, threshold = parallel_analysis(
        pa_z,
        iterations=cfg.pa_iterations,
        quantile=cfg.pa_quantile,
        max_components=cfg.max_components,
        seed=cfg.random_seed,
    )
    logging.info("Parallel analysis selected %s component(s) from %s candidate features", selected, len(kept))

    if len(train) > cfg.pca_max_rows:
        fit_idx = rng.choice(len(train), size=cfg.pca_max_rows, replace=False)
        fit_frame = train.iloc[np.sort(fit_idx)]
    else:
        fit_frame = train
    fit_raw, _ = prepare_numeric_matrix(fit_frame, kept, caps=caps)
    scaler = StandardScaler().fit(fit_raw)
    fit_z = scaler.transform(fit_raw)
    n_fit_components = min(cfg.max_components, fit_z.shape[1], fit_z.shape[0] - 1)
    pca = PCA(n_components=n_fit_components, svd_solver="randomized", random_state=cfg.random_seed).fit(fit_z)

    full_raw, _ = prepare_numeric_matrix(lagged, kept, caps=caps)
    full_z = scaler.transform(full_raw)
    scores = full_z @ pca.components_[:selected].T
    selected_components, scores = deterministic_component_signs(pca.components_[:selected], scores)

    scored = lagged.copy()
    for k in range(selected):
        scored[f"DD_PC{k + 1}"] = scores[:, k].astype(np.float32)

    loadings = pd.DataFrame(
        selected_components.T * np.sqrt(pca.explained_variance_[:selected]),
        index=kept,
        columns=[f"DD_PC{k + 1}" for k in range(selected)],
    ).reset_index().rename(columns={"index": "feature"})

    artifacts = PCAArtifacts(
        feature_names=list(kept),
        raw_feature_names=list(feature_cols),
        selected_components=selected,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        winsor_caps=caps,
        components=selected_components,
        explained_variance_ratio=pca.explained_variance_ratio_[:selected],
        observed_eigenvalues=observed,
        random_threshold=threshold,
        train_player_ids=list(train_ids),
        train_rows=int(len(train)),
        pca_fit_rows=int(len(fit_frame)),
        pa_rows=int(len(pa_frame)),
    )
    return scored, artifacts, loadings


def save_pca_artifacts(artifacts: PCAArtifacts, loadings: pd.DataFrame, output_dir: Path, cfg: BuildConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "se1_data_driven_transform.npz",
        feature_names=np.asarray(artifacts.feature_names, dtype=object),
        scaler_mean=artifacts.scaler_mean,
        scaler_scale=artifacts.scaler_scale,
        winsor_caps=artifacts.winsor_caps,
        components=artifacts.components,
        explained_variance_ratio=artifacts.explained_variance_ratio,
    )
    transform_json = {
        "script_version": SCRIPT_VERSION,
        "feature_names": artifacts.feature_names,
        "raw_feature_names": artifacts.raw_feature_names,
        "selected_components": artifacts.selected_components,
        "preprocessing": {
            "lag_days": cfg.lag_days,
            "exclude_current_day": True,
            "transform": "log1p(nonnegative lagged confidence-weighted consequent counts)",
            "winsor_quantile": cfg.winsor_quantile,
            "winsor_caps": artifacts.winsor_caps.tolist(),
            "scaler_mean": artifacts.scaler_mean.tolist(),
            "scaler_scale": artifacts.scaler_scale.tolist(),
        },
        "components": artifacts.components.tolist(),
        "explained_variance_ratio": artifacts.explained_variance_ratio.tolist(),
        "parallel_analysis": {
            "iterations": cfg.pa_iterations,
            "quantile": cfg.pa_quantile,
            "observed_eigenvalues": artifacts.observed_eigenvalues.tolist(),
            "random_eigenvalue_threshold": artifacts.random_threshold.tolist(),
        },
        "training": {
            "train_players_requested": cfg.train_players,
            "train_player_count": len(artifacts.train_player_ids),
            "train_rows": artifacts.train_rows,
            "pca_fit_rows": artifacts.pca_fit_rows,
            "parallel_analysis_rows": artifacts.pa_rows,
            "random_seed": cfg.random_seed,
        },
    }
    (output_dir / "se1_data_driven_transform.json").write_text(
        json.dumps(transform_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    loadings.to_csv(output_dir / "se1_data_driven_loadings.csv", index=False)
    pd.DataFrame(
        {
            "component": np.arange(1, len(artifacts.observed_eigenvalues) + 1),
            "observed_eigenvalue": artifacts.observed_eigenvalues,
            "random_95pct_threshold": artifacts.random_threshold,
            "retained": np.arange(1, len(artifacts.observed_eigenvalues) + 1) <= artifacts.selected_components,
        }
    ).to_csv(output_dir / "se1_parallel_analysis.csv", index=False)
    pd.Series(artifacts.train_player_ids, name=cfg.id_col).to_csv(
        output_dir / "se1_training_player_ids.csv.gz", index=False, compression="gzip"
    )


# ---------------------------------------------------------------------------
# Diagnostics and final chunked merge
# ---------------------------------------------------------------------------


def calculate_alignment(
    panel_path: Path,
    scored_features: pd.DataFrame,
    *,
    id_col: str,
    panel_date_col: str,
    output_dir: Path,
) -> Optional[pd.DataFrame]:
    header = pd.read_csv(panel_path, nrows=0).columns.tolist()
    ac_candidates = [c for c in ["PCA0_7d", "PCA1_7d", "PCA0", "PCA1"] if c in header]
    dd_cols = [c for c in scored_features.columns if c.startswith("DD_PC")]
    if len(ac_candidates) < 2 or not dd_cols:
        return None
    usecols = [id_col, panel_date_col] + ac_candidates
    panel = pd.read_csv(panel_path, usecols=usecols, dtype={id_col: "string"}, low_memory=False)
    panel[id_col] = canonical_id(panel[id_col])
    panel[panel_date_col] = canonical_date(panel[panel_date_col])
    panel = panel.rename(columns={panel_date_col: "__date"})
    joined = panel.merge(scored_features[[id_col, "__date"] + dd_cols], on=[id_col, "__date"], how="inner")
    cols = ac_candidates + dd_cols
    corr = joined[cols].apply(pd.to_numeric, errors="coerce").corr()
    output_dir.mkdir(parents=True, exist_ok=True)
    corr.to_csv(output_dir / "se1_alignment_correlations.csv")
    return corr


def append_features_to_panel(
    panel_path: Path,
    output_path: Path,
    scored_features: pd.DataFrame,
    *,
    id_col: str,
    panel_date_col: str,
    chunksize: int,
    overwrite: bool,
    replace_existing: bool,
) -> Dict[str, object]:
    if panel_path.resolve() == output_path.resolve():
        raise ValueError("Input and output panel paths must differ; the original panel will never be overwritten")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite-output to replace it.")

    feature_cols = [c for c in scored_features.columns if c not in {id_col, "__date"}]
    key_duplicates = int(scored_features.duplicated([id_col, "__date"]).sum())
    if key_duplicates:
        raise ValueError(f"Scored feature table has {key_duplicates} duplicate player-date keys")
    feature_lookup = scored_features.set_index([id_col, "__date"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    first = True
    rows_written = 0
    unmatched_rows = 0
    original_columns: Optional[List[str]] = None
    for chunk in pd.read_csv(panel_path, chunksize=chunksize, dtype={id_col: "string"}, low_memory=False):
        if original_columns is None:
            original_columns = chunk.columns.tolist()
        if id_col not in chunk.columns or panel_date_col not in chunk.columns:
            raise ValueError(f"Panel chunk lacks {id_col} or {panel_date_col}")
        if replace_existing:
            drop_cols = [c for c in chunk.columns if c.startswith("rule__") or re.fullmatch(r"DD_PC\d+", c)]
            if drop_cols:
                chunk = chunk.drop(columns=drop_cols)
        else:
            collision = sorted(set(feature_cols) & set(chunk.columns))
            if collision:
                raise ValueError(f"Benchmark columns already exist in panel: {collision[:20]}")

        keys = pd.DataFrame(
            {
                id_col: canonical_id(chunk[id_col]),
                "__date": canonical_date(chunk[panel_date_col]),
            },
            index=chunk.index,
        )
        index = pd.MultiIndex.from_frame(keys[[id_col, "__date"]])
        matched = feature_lookup.reindex(index)
        matched.index = chunk.index
        unmatched_rows += int(matched.isna().all(axis=1).sum())
        matched = matched.fillna(0.0)
        out_chunk = pd.concat([chunk, matched[feature_cols]], axis=1)
        out_chunk.to_csv(temp_path, mode="w" if first else "a", header=first, index=False, encoding="utf-8-sig")
        first = False
        rows_written += len(out_chunk)
        logging.info("Wrote %s rows to temporary output", f"{rows_written:,}")
    atomic_replace(temp_path, output_path)
    return {
        "rows_written": rows_written,
        "feature_columns_added": feature_cols,
        "feature_column_count": len(feature_cols),
        "rows_without_feature_key": unmatched_rows,
        "original_column_count": len(original_columns or []),
        "final_column_count": len(original_columns or []) + len(feature_cols),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build all-consequent, data-driven SE.1 benchmark columns on Server 2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--rule-input-dir", default="process/2025",
                        help="V3 corrected rule counts; default preserves old behavior")
    parser.add_argument("--panel", default="process/2025/dwithLevel20q.csv")
    parser.add_argument("--output-panel", default="process/2025/d2026R3.csv")
    parser.add_argument("--work-dir", default="output/2026/se1_server2_work")
    parser.add_argument("--output-dir", default="output/2026/se1_server2")
    parser.add_argument("--id-col", default="characterid")
    parser.add_argument("--panel-date-col", default="date")
    parser.add_argument("--rule-date-col", default="day")
    parser.add_argument("--lag-days", type=int, default=7)
    parser.add_argument("--train-players", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=124)
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--pa-iterations", type=int, default=100)
    parser.add_argument("--pa-quantile", type=float, default=0.95)
    parser.add_argument("--pa-max-rows", type=int, default=100000)
    parser.add_argument("--max-components", type=int, default=12)
    parser.add_argument("--pca-max-rows", type=int, default=500000)
    parser.add_argument("--min-nonzero-rows", type=int, default=50)
    parser.add_argument("--min-nonzero-rate", type=float, default=0.0001)
    parser.add_argument("--winsor-quantile", type=float, default=0.999)
    parser.add_argument("--max-rules-per-consequent", type=int, default=50)
    parser.add_argument(
        "--rule-weight",
        choices=["confidence", "support", "support_x_confidence", "unit"],
        default="confidence",
        help="Used only if counts must be reconstructed from seq_encode.csv.",
    )
    parser.add_argument(
        "--exclude-consequents",
        nargs="*",
        default=list(DEFAULT_TECHNICAL_CONSEQUENTS),
        help="Technical events excluded before data-driven selection; do not list substantive actions here.",
    )
    parser.add_argument("--force-rebuild-counts", action="store_true")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument(
        "--keep-existing-benchmark-columns",
        action="store_true",
        help="Fail on benchmark-column collisions instead of replacing stale rule__/DD_PC columns.",
    )
    parser.add_argument(
        "--stop-after",
        choices=["counts", "lag", "pca", "merge"],
        default="merge",
        help="Supports partial reruns without editing the source file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve()
    cfg = BuildConfig(
        project_root=str(root),
        rule_input_dir=args.rule_input_dir,
        panel_path=args.panel,
        output_panel_path=args.output_panel,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        id_col=args.id_col,
        panel_date_col=args.panel_date_col,
        rule_date_col=args.rule_date_col,
        lag_days=args.lag_days,
        train_players=args.train_players,
        random_seed=args.seed,
        chunksize=args.chunksize,
        pa_iterations=args.pa_iterations,
        pa_quantile=args.pa_quantile,
        pa_max_rows=args.pa_max_rows,
        max_components=args.max_components,
        pca_max_rows=args.pca_max_rows,
        min_nonzero_rows=args.min_nonzero_rows,
        min_nonzero_rate=args.min_nonzero_rate,
        winsor_quantile=args.winsor_quantile,
        max_rules_per_consequent=args.max_rules_per_consequent,
        rule_weight=args.rule_weight,
        exclude_consequents=tuple(args.exclude_consequents),
        force_rebuild_counts=args.force_rebuild_counts,
        overwrite_output=args.overwrite_output,
        replace_existing_benchmark_columns=not args.keep_existing_benchmark_columns,
        stop_after=args.stop_after,
    )
    panel_path = resolve(root, cfg.panel_path)
    output_panel_path = resolve(root, cfg.output_panel_path)
    work_dir = resolve(root, cfg.work_dir)
    output_dir = resolve(root, cfg.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir / "build_se1_server2.log")

    started = time.time()
    logging.info("SE.1 Server-2 builder version: %s", SCRIPT_VERSION)
    logging.info("Project root: %s", root)
    logging.info("Input panel: %s", panel_path)
    logging.info("Output panel: %s", output_panel_path)
    if not panel_path.exists():
        raise FileNotFoundError(panel_path)
    if output_panel_path.exists() and not cfg.overwrite_output and cfg.stop_after == "merge":
        raise FileExistsError(
            f"Output exists: {output_panel_path}. The input is protected; use --overwrite-output only if replacement is intended."
        )

    panel_keys, actual_panel_date_col = read_panel_keys(
        panel_path, cfg.id_col, [cfg.panel_date_col, "date", "day", "dayiddate"]
    )
    cfg.panel_date_col = actual_panel_date_col
    logging.info(
        "Panel key grid: %s unique player-days, %s players",
        f"{len(panel_keys):,}",
        f"{panel_keys[cfg.id_col].nunique():,}",
    )

    counts, source = load_or_build_rule_counts(cfg, root, work_dir)
    counts_cache = cache_write(counts, work_dir / "all_consequent_user_day_counts")
    (output_dir / "rule_feature_source.json").write_text(
        json.dumps(asdict(source), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logging.info(
        "Rule source=%s; consequents=%s; expected-action coverage=%.1f%%",
        source.source_type,
        source.n_consequents,
        100 * source.coverage_rate,
    )
    if source.missing_expected_actions:
        logging.warning("Expected major actions missing from rule counts: %s", source.missing_expected_actions)
    if cfg.stop_after == "counts":
        logging.info("Stopped after count construction as requested.")
        return 0

    lagged, consequence_mapping = build_lagged_rule_features(
        panel_keys, counts, id_col=cfg.id_col, lag_days=cfg.lag_days
    )
    lag_cache = cache_write(lagged, work_dir / f"all_consequent_rule_features_lag{cfg.lag_days}")
    pd.DataFrame(
        [{"consequent": key, "output_column": value} for key, value in consequence_mapping.items()]
    ).to_csv(output_dir / "rule_consequent_column_map.csv", index=False)
    if cfg.stop_after == "lag":
        logging.info("Stopped after lag construction as requested.")
        return 0

    train_ids = select_train_ids(
        panel_keys, id_col=cfg.id_col, n_players=cfg.train_players, seed=cfg.random_seed
    )
    scored, artifacts, loadings = fit_and_score_pca(
        lagged, cfg=cfg, train_ids=train_ids, work_dir=work_dir
    )
    scored_cache = cache_write(scored, work_dir / "all_consequent_rule_features_with_dd_scores")
    save_pca_artifacts(artifacts, loadings, output_dir, cfg)
    calculate_alignment(
        panel_path,
        scored,
        id_col=cfg.id_col,
        panel_date_col=cfg.panel_date_col,
        output_dir=output_dir,
    )
    if cfg.stop_after == "pca":
        logging.info("Stopped after PCA as requested.")
        return 0

    merge_stats = append_features_to_panel(
        panel_path,
        output_panel_path,
        scored,
        id_col=cfg.id_col,
        panel_date_col=cfg.panel_date_col,
        chunksize=cfg.chunksize,
        overwrite=cfg.overwrite_output,
        replace_existing=cfg.replace_existing_benchmark_columns,
    )

    manifest = {
        "script_version": SCRIPT_VERSION,
        "started_unix": started,
        "finished_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "config": asdict(cfg),
        "input_panel": file_signature(panel_path),
        "output_panel": file_signature(output_panel_path),
        "rule_feature_source": asdict(source),
        "counts_cache": str(counts_cache),
        "lag_cache": str(lag_cache),
        "scored_cache": str(scored_cache),
        "selected_components": artifacts.selected_components,
        "selected_component_columns": [f"DD_PC{i + 1}" for i in range(artifacts.selected_components)],
        "merge": merge_stats,
    }
    (output_dir / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logging.info("Completed. Final panel: %s", output_panel_path)
    logging.info("Added %s feature columns; selected %s data-driven dimensions.", merge_stats["feature_column_count"], artifacts.selected_components)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("Interrupted by user. Existing input files were not modified.")
        raise SystemExit(130)
    except Exception:
        logging.exception("SE.1 benchmark construction failed")
        raise
