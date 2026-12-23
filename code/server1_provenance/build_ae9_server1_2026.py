#!/usr/bin/env python3
"""
Build the upstream raw-sequence inputs needed to close AE.9 (R5.44.40).

Purpose
-------
This script is deliberately isolated from the legacy Server-1 pipeline.  It does
NOT call process-v2.py, does NOT overwrite existing data, and does NOT trust the
legacy integer action codes (where historical copies may contain collisions).
It reads the action-name sequence column (actions_str) from the already-built
session file and reconstructs only the quantities needed for AE.9:

1. Rule-level population support and confidence for focal singleton consequents.
2. A no-positive-confidence-screen, support-prioritized rule-space audit.
3. Player-day action scores for:
   a) the R5.44.40 manuscript's fixed support-top-10 rule set, equal weighted;
   b) the same fixed rule set, support weighted (the reviewer-requested test);
   c) confidence-prioritized top-10 rules, equal weighted (ranking sensitivity).
4. K=10/100/1000 availability/cutoff diagnostics and support-vs-confidence overlap.
5. An audit comparing the raw-session support reconstructed here with the support
   printed in R5.44.40 Appendix Table A10.

Required input
--------------
Default: process/2025/seq_encode.csv
Columns: characterid, day (or date), actions_str. session_id is optional.
The action-name column is used; actions_code_str is intentionally ignored.

Outputs (copy the whole directory to Server 2)
------------------------------------------------
process/2026/ae9_server1/
  ae9_action_scores_2011.csv.gz        REQUIRED by patched Server-2 dashboard
  ae9_rule_metadata_2011.csv           REQUIRED by patched Server-2 dashboard
  ae9_rule_space_audit.csv              reviewer/audit support
  ae9_rule_ranking_overlap.csv          reviewer/audit support
  ae9_paper_top10_support_audit.csv     integrity check against Table A10
  ae9_selected_rules.csv                selected rules and weights
  ae9_server1_manifest.json             provenance / QA
  COPY_TO_SERVER2.txt                   exact copy instructions

Methodological notes
--------------------
- Focal consequents: AchievementMake, Levelup, PVE, FriendMake, GuildJoin.
- Sequential-rule occurrence follows the SPMF/TNS definition for X ==> {Y}:
  all antecedent items in X occur before a subsequent Y within the same session.
- Population support is the number of sessions satisfying the rule.
- Confidence = support(X ==> Y) / support(X).
- The empty antecedent used in the manuscript table is retained as a transparent
  pseudo-rule; its confidence is the consequent session prevalence.
- Player-day rule frequency is the number of sessions that satisfy the rule.
  This is the closest direct player-level analogue of TNS support and avoids the
  legacy contiguous-substring matcher.
- The support-weighted AE.9 score uses exactly the manuscript's R5.44.40 top-10
  rule set. Thus the only intended perturbation is the second-stage weight.
- The confidence-ranked sensitivity is built from the reconstructed candidate
  rule space and is explicitly labeled an alternative measurement sensitivity.

Dependencies: numpy, pandas. No Java/SPMF rerun is required.
"""

from __future__ import print_function

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_VERSION = "2026.09.21-AE9-server1-v1"

ID_COL_DEFAULT = "characterid"
DATE_CANDIDATES = ("day", "date")
ACTIONS = (
    "Login",
    "PVE",
    "PVP",
    "Trade",
    "FriendMake",
    "GuildJoin",
    "SkillChange",
    "Levelup",
    "AchievementMake",
    "QuestComplete",
    "Logout",
)
FOCAL_ACTIONS = (
    "AchievementMake",
    "Levelup",
    "PVE",
    "FriendMake",
    "GuildJoin",
)

# Exact R5.44.40 Appendix Table A10 rule set and printed support counts.
# A blank tuple denotes the manuscript's "--" / empty-antecedent baseline rule.
PAPER_TOP10 = {
    "PVE": [
        ((), 5694288),
        (("AchievementMake",), 2630487),
        (("Levelup",), 2336893),
        (("Levelup", "AchievementMake"), 1908554),
        (("SkillChange",), 1598726),
        (("QuestComplete",), 1484240),
        (("SkillChange", "Levelup"), 1446124),
        (("Login", "AchievementMake"), 1442821),
        (("SkillChange", "AchievementMake"), 1420839),
        (("SkillChange", "Levelup", "AchievementMake"), 1349234),
    ],
    "FriendMake": [
        ((), 587769),
        (("QuestComplete",), 191568),
        (("PVE", "QuestComplete"), 175920),
        (("Login", "QuestComplete"), 150591),
        (("AchievementMake", "QuestComplete"), 144273),
        (("Login", "PVE", "QuestComplete"), 137792),
        (("PVE", "AchievementMake", "QuestComplete"), 136231),
        (("PVE", "Trade"), 112699),
        (("Login", "AchievementMake", "QuestComplete"), 111546),
        (("Login", "PVE", "Trade"), 84153),
    ],
    "GuildJoin": [
        (("FriendMake", "AchievementMake"), 33641),
        ((), 31287),
        (("PVE", "FriendMake", "AchievementMake"), 30163),
        (("FriendMake", "QuestComplete"), 27222),
        (("Trade", "FriendMake"), 26722),
        (("PVE", "FriendMake", "QuestComplete"), 26392),
        (("PVE", "Trade", "FriendMake"), 23847),
        (("FriendMake", "AchievementMake", "QuestComplete"), 23243),
        (("Trade", "SkillChange"), 18329),
        (("PVE", "Trade", "SkillChange"), 16941),
    ],
    "Levelup": [
        ((), 2833223),
        (("PVE",), 2627583),
        (("AchievementMake",), 2101861),
        (("PVE", "AchievementMake"), 1961835),
        (("Login", "PVE"), 1402556),
        (("SkillChange",), 1242143),
        (("PVE", "SkillChange"), 1239332),
        (("SkillChange", "AchievementMake"), 1183745),
        (("PVE", "SkillChange", "AchievementMake"), 1182545),
        (("Login", "AchievementMake"), 961257),
    ],
    "AchievementMake": [
        ((), 3397811),
        (("PVE",), 2919575),
        (("Levelup",), 2041762),
        (("PVE", "Levelup"), 1906951),
        (("Login", "PVE"), 1704314),
        (("SkillChange",), 1358246),
        (("PVE", "SkillChange"), 1347490),
        (("SkillChange", "Levelup"), 1260939),
        (("PVE", "SkillChange", "Levelup"), 1259451),
        (("QuestComplete",), 1139964),
    ],
}


# ---------- small utilities ----------

def canonical_id(value):
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def canonical_day(value):
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return ""
    return pd.Timestamp(dt).strftime("%Y-%m-%d")


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(str(tmp), str(path))


def sha256_file(path, block=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_path(root, value):
    p = Path(value)
    return p if p.is_absolute() else (Path(root) / p)


def find_date_col(path):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    for c in DATE_CANDIDATES:
        if c in header:
            return c
    raise ValueError("Input must contain day or date: %s" % path)


def parse_actions(text, action_to_bit):
    """Return presence mask + last-target before masks in one pass."""
    presence = 0
    before = {}
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return presence, before
    for token in str(text).split():
        bit = action_to_bit.get(token)
        if bit is None:
            continue
        if token in FOCAL_ACTIONS:
            # Current seen set is exactly the set appearing before this occurrence.
            before[token] = presence & ~bit
        presence |= bit
    return presence, before


def popcount(x):
    try:
        return int(x.bit_count())
    except AttributeError:
        return bin(int(x)).count("1")


def mask_to_actions(mask, action_to_bit):
    pairs = []
    for a in ACTIONS:
        bit = action_to_bit[a]
        if mask & bit:
            pairs.append(a)
    return tuple(pairs)


def actions_to_mask(actions, action_to_bit):
    out = 0
    for a in actions:
        if a not in action_to_bit:
            raise KeyError("Unknown action in rule: %s" % a)
        out |= action_to_bit[a]
    return out


def rule_id(antecedent, consequent):
    lhs = ",".join(antecedent) if antecedent else "--"
    return "%s ==> %s" % (lhs, consequent)


# ---------- first pass: exact support/confidence sufficient statistics ----------

def scan_mask_counts(seq_path, id_col, date_col, chunksize, action_to_bit, progress_every):
    max_mask = 1 << len(ACTIONS)
    presence_counts = np.zeros(max_mask, dtype=np.int64)
    before_counts = {a: np.zeros(max_mask, dtype=np.int64) for a in FOCAL_ACTIONS}
    observed_actions = defaultdict(int)
    n_rows = 0
    n_bad_keys = 0
    started = time.time()

    usecols = [id_col, date_col, "actions_str"]
    for chunk_no, chunk in enumerate(
        pd.read_csv(seq_path, usecols=usecols, chunksize=chunksize, dtype={id_col: "string"}, low_memory=False),
        start=1,
    ):
        for cid, day, actions_str in chunk.itertuples(index=False, name=None):
            if pd.isna(cid) or pd.isna(day):
                n_bad_keys += 1
            presence, before = parse_actions(actions_str, action_to_bit)
            presence_counts[presence] += 1
            for token, bit in action_to_bit.items():
                if presence & bit:
                    observed_actions[token] += 1
            for a, mask in before.items():
                before_counts[a][mask] += 1
            n_rows += 1
        if progress_every and (chunk_no % progress_every == 0):
            elapsed = max(time.time() - started, 1.0)
            print("[pass1] sessions=%s elapsed=%.1fs rate=%.0f/s" % (format(n_rows, ","), elapsed, n_rows / elapsed), flush=True)

    return {
        "presence_counts": presence_counts,
        "before_counts": before_counts,
        "n_sequences": int(n_rows),
        "n_bad_keys": int(n_bad_keys),
        "observed_action_tokens": dict(observed_actions),
    }


def superset_sum(counts):
    """Fast zeta transform: result[mask] = sum counts[superset of mask]."""
    out = counts.astype(np.int64, copy=True)
    n_bits = int(round(math.log(len(out), 2)))
    for b in range(n_bits):
        bit = 1 << b
        for mask in range(len(out)):
            if (mask & bit) == 0:
                out[mask] += out[mask | bit]
    return out


def build_rule_space(stats, action_to_bit, include_empty=True):
    presence_superset = superset_sum(stats["presence_counts"])
    n_sequences = int(stats["n_sequences"])
    rows = []

    for consequent in FOCAL_ACTIONS:
        target_bit = action_to_bit[consequent]
        before_superset = superset_sum(stats["before_counts"][consequent])
        allowed_mask = ((1 << len(ACTIONS)) - 1) & ~target_bit
        sub = allowed_mask
        masks = []
        if include_empty:
            masks.append(0)
        while sub:
            masks.append(sub)
            sub = (sub - 1) & allowed_mask

        for ante_mask in masks:
            sup = int(before_superset[ante_mask])
            if sup <= 0:
                continue
            ante_n = n_sequences if ante_mask == 0 else int(presence_superset[ante_mask])
            conf = float(sup) / float(ante_n) if ante_n > 0 else np.nan
            antecedent = mask_to_actions(ante_mask, action_to_bit)
            rows.append({
                "rule_id": rule_id(antecedent, consequent),
                "antecedent": ", ".join(antecedent) if antecedent else "--",
                "consequent": consequent,
                "focal_action": consequent,
                "antecedent_mask": int(ante_mask),
                "antecedent_size": int(popcount(ante_mask)),
                "support": int(sup),
                "support_count": int(sup),
                "support_rate": float(sup) / float(n_sequences) if n_sequences else np.nan,
                "antecedent_support_count": int(ante_n),
                "confidence": conf,
                "pseudo_empty_antecedent": bool(ante_mask == 0),
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No positive-support focal rules were reconstructed.")

    # TNS nonredundancy restricted to the manuscript's singleton-consequent object.
    # For fixed singleton Y, r(X->Y) is redundant if a strict subset X1 has the
    # same support and confidence. Since support>0, same support+confidence is
    # equivalent to same support_count + antecedent_support_count.
    frame["nonredundant_singleton"] = True
    for consequent, idx in frame.groupby("consequent").groups.items():
        positions = list(idx)
        by_pair = defaultdict(list)
        for pos in positions:
            row = frame.loc[pos]
            by_pair[(int(row["support_count"]), int(row["antecedent_support_count"]))].append(pos)
        for positions2 in by_pair.values():
            positions2 = sorted(positions2, key=lambda p: int(frame.loc[p, "antecedent_size"]))
            kept_masks = []
            for pos in positions2:
                mask = int(frame.loc[pos, "antecedent_mask"])
                redundant = any((km != mask) and ((km & mask) == km) for km in kept_masks)
                if redundant:
                    frame.at[pos, "nonredundant_singleton"] = False
                else:
                    kept_masks.append(mask)

    # Rank only nonredundant rules; deterministic tie-breaking favors confidence,
    # then shorter antecedents, then textual rule_id for support ranking.
    frame["rank_support"] = np.nan
    frame["rank_confidence"] = np.nan
    for consequent, d0 in frame[frame["nonredundant_singleton"]].groupby("consequent"):
        d = d0.sort_values(
            ["support_count", "confidence", "antecedent_size", "rule_id"],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
        frame.loc[d.index, "rank_support"] = np.arange(1, len(d) + 1)
        c = d0.sort_values(
            ["confidence", "support_count", "antecedent_size", "rule_id"],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
        frame.loc[c.index, "rank_confidence"] = np.arange(1, len(c) + 1)

    # Annotate manuscript top-10 membership and reported supports.
    frame["paper_top10"] = False
    frame["paper_rank"] = np.nan
    frame["paper_reported_support"] = np.nan
    for consequent, rules in PAPER_TOP10.items():
        for rank, (ante, reported) in enumerate(rules, start=1):
            rid = rule_id(tuple(ante), consequent)
            hit = frame.index[frame["rule_id"].eq(rid)]
            if len(hit):
                pos = hit[0]
                frame.at[pos, "paper_top10"] = True
                frame.at[pos, "paper_rank"] = rank
                frame.at[pos, "paper_reported_support"] = int(reported)

    return frame


# ---------- selections / audit ----------

def paper_rules_from_space(rule_space, action_to_bit):
    rows = []
    lookup = rule_space.set_index("rule_id", drop=False)
    for consequent in FOCAL_ACTIONS:
        for rank, (ante, reported) in enumerate(PAPER_TOP10[consequent], start=1):
            rid = rule_id(tuple(ante), consequent)
            if rid not in lookup.index:
                raise RuntimeError("Paper top-10 rule is absent from reconstructed rule space: %s" % rid)
            row = lookup.loc[rid].to_dict()
            row["selection"] = "paper_support_top10"
            row["selection_rank"] = rank
            row["paper_reported_support"] = int(reported)
            rows.append(row)
    return pd.DataFrame(rows)


def select_exact(rule_space, mode, k):
    rows = []
    base = rule_space[rule_space["nonredundant_singleton"]].copy()
    for action in FOCAL_ACTIONS:
        d = base[base["consequent"].eq(action)].copy()
        if mode == "support":
            d = d.sort_values(
                ["support_count", "confidence", "antecedent_size", "rule_id"],
                ascending=[False, False, True, True], kind="mergesort"
            )
        elif mode == "confidence":
            d = d.sort_values(
                ["confidence", "support_count", "antecedent_size", "rule_id"],
                ascending=[False, False, True, True], kind="mergesort"
            )
        else:
            raise ValueError(mode)
        d = d.head(k).copy()
        d["selection"] = "exact_%s_top%d" % (mode, k)
        d["selection_rank"] = np.arange(1, len(d) + 1)
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_audits(rule_space, paper_selected, k_values):
    audit_rows = []
    overlap_rows = []
    base = rule_space[rule_space["nonredundant_singleton"]].copy()

    for action in FOCAL_ACTIONS:
        d = base[base["consequent"].eq(action)].sort_values(
            ["support_count", "confidence", "antecedent_size", "rule_id"],
            ascending=[False, False, True, True], kind="mergesort"
        )
        dc = base[base["consequent"].eq(action)].sort_values(
            ["confidence", "support_count", "antecedent_size", "rule_id"],
            ascending=[False, False, True, True], kind="mergesort"
        )
        for k in k_values:
            kth = int(d.iloc[k - 1]["support_count"]) if len(d) >= k else np.nan
            ties = int((d["support_count"] == kth).sum()) if pd.notna(kth) else 0
            audit_rows.append({
                "Action": action,
                "Requested K": int(k),
                "Positive-support candidate rules": int((rule_space["consequent"].eq(action)).sum()),
                "Nonredundant singleton rules": int(len(d)),
                "K available": bool(len(d) >= k),
                "Achieved support at K": kth,
                "Rules tied at cutoff support": ties,
                "Confidence screen": "none (confidence computed descriptively)",
                "Support ranking": "support desc; confidence as deterministic tie-break only",
            })
            n = min(k, len(d), len(dc))
            if n:
                s = set(d.head(n)["rule_id"].astype(str))
                c = set(dc.head(n)["rule_id"].astype(str))
                denom = len(s | c)
                overlap_rows.append({
                    "Action": action,
                    "K": int(k),
                    "Support-top-K size": len(s),
                    "Confidence-top-K size": len(c),
                    "Intersection": len(s & c),
                    "Jaccard overlap": float(len(s & c)) / float(denom) if denom else np.nan,
                })

    paper_audit = paper_selected[[
        "rule_id", "consequent", "selection_rank", "paper_reported_support",
        "support_count", "support_rate", "confidence", "antecedent_support_count",
        "nonredundant_singleton", "rank_support", "rank_confidence"
    ]].copy()
    paper_audit["support_abs_diff"] = paper_audit["support_count"] - paper_audit["paper_reported_support"]
    denom = paper_audit["paper_reported_support"].replace(0, np.nan).astype(float)
    paper_audit["support_rel_diff"] = paper_audit["support_abs_diff"].abs().astype(float) / denom
    return pd.DataFrame(audit_rows), pd.DataFrame(overlap_rows), paper_audit


# ---------- second pass: compact player-day action scores ----------

def make_lookup(selected, action_to_bit, weight_kind, max_mask):
    """Return lookup[action][before_mask] -> action score contributed by one session."""
    result = {}
    for action in FOCAL_ACTIONS:
        d = selected[selected["consequent"].eq(action)].copy()
        if d.empty:
            result[action] = np.zeros(max_mask, dtype=np.float64)
            continue
        if weight_kind == "support":
            w = pd.to_numeric(d["support_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if w.sum() <= 0:
                w = np.repeat(1.0 / len(d), len(d))
            else:
                w = w / w.sum()
        elif weight_kind == "equal":
            w = np.repeat(1.0 / len(d), len(d))
        else:
            raise ValueError(weight_kind)
        masks = d["antecedent_mask"].astype(int).tolist()
        lut = np.zeros(max_mask, dtype=np.float64)
        for before_mask in range(max_mask):
            total = 0.0
            for rm, weight in zip(masks, w):
                if (before_mask & rm) == rm:
                    total += float(weight)
            lut[before_mask] = total
        result[action] = lut
    return result


def scan_player_day_scores(
    seq_path, out_path, id_col, date_col, chunksize, action_to_bit,
    paper_selected, confidence_selected, exact_support_selected, progress_every,
):
    max_mask = 1 << len(ACTIONS)
    luts = {
        "support_equal": make_lookup(paper_selected, action_to_bit, "equal", max_mask),
        "support_weighted": make_lookup(paper_selected, action_to_bit, "support", max_mask),
        "confidence_ranked": make_lookup(confidence_selected, action_to_bit, "equal", max_mask),
        # diagnostic only; lets us separate focal-rule-set fidelity from raw ranking differences.
        "exact_support_equal": make_lookup(exact_support_selected, action_to_bit, "equal", max_mask),
    }
    variants = tuple(luts.keys())
    score_cols = ["AE9SRC__%s__%s" % (v, a) for v in variants for a in FOCAL_ACTIONS]
    header = [id_col, "day"] + score_cols

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    usecols = [id_col, date_col, "actions_str"]
    n_rows = 0
    n_group_rows = 0
    started = time.time()
    first_write = True

    for chunk_no, chunk in enumerate(
        pd.read_csv(seq_path, usecols=usecols, chunksize=chunksize, dtype={id_col: "string"}, low_memory=False),
        start=1,
    ):
        records = []
        for cid, day_raw, actions_str in chunk.itertuples(index=False, name=None):
            cid2 = canonical_id(cid)
            day = canonical_day(day_raw)
            if not cid2 or not day:
                continue
            _, before = parse_actions(actions_str, action_to_bit)
            vals = []
            for variant in variants:
                for action in FOCAL_ACTIONS:
                    mask = before.get(action)
                    vals.append(float(luts[variant][action][mask]) if mask is not None else 0.0)
            records.append([cid2, day] + vals)
            n_rows += 1

        if records:
            df = pd.DataFrame.from_records(records, columns=header)
            # Chunk-local aggregation keeps transfer compact. A player-day split at a
            # chunk boundary may appear twice; Server 2 groups once more before merge.
            g = df.groupby([id_col, "day"], as_index=False, sort=False)[score_cols].sum()
            g.to_csv(
                out_path, mode="wt" if first_write else "at", index=False,
                header=first_write, compression="gzip"
            )
            first_write = False
            n_group_rows += len(g)

        if progress_every and (chunk_no % progress_every == 0):
            elapsed = max(time.time() - started, 1.0)
            print("[pass2] sessions=%s chunk-groups=%s elapsed=%.1fs rate=%.0f/s" % (
                format(n_rows, ","), format(n_group_rows, ","), elapsed, n_rows / elapsed
            ), flush=True)

    return {
        "session_rows_processed": int(n_rows),
        "chunk_group_rows_written": int(n_group_rows),
        "columns": header,
        "variants": list(variants),
    }


# ---------- synthetic checks ----------

def self_test():
    action_to_bit = {a: (1 << i) for i, a in enumerate(ACTIONS)}
    # Rule PVE,Levelup ==> AchievementMake should hit first sequence only.
    seqs = [
        "Login PVE Levelup AchievementMake Logout",
        "Login AchievementMake PVE Levelup Logout",
        "Login PVE AchievementMake Levelup AchievementMake Logout",
    ]
    presence = np.zeros(1 << len(ACTIONS), dtype=np.int64)
    before_counts = {a: np.zeros(1 << len(ACTIONS), dtype=np.int64) for a in FOCAL_ACTIONS}
    for s in seqs:
        pm, before = parse_actions(s, action_to_bit)
        presence[pm] += 1
        for a, m in before.items():
            before_counts[a][m] += 1
    stats = {"presence_counts": presence, "before_counts": before_counts, "n_sequences": len(seqs)}
    rs = build_rule_space(stats, action_to_bit, include_empty=True)
    rid = rule_id(("PVE", "Levelup"), "AchievementMake")
    row = rs.loc[rs["rule_id"].eq(rid)].iloc[0]
    # seq1 and seq3 have both PVE and Levelup before the last AchievementMake.
    assert int(row["support_count"]) == 2, row.to_dict()
    # all 3 sequences contain PVE+Levelup somewhere.
    assert int(row["antecedent_support_count"]) == 3, row.to_dict()
    assert abs(float(row["confidence"]) - 2.0 / 3.0) < 1e-12
    empty = rs.loc[rs["rule_id"].eq(rule_id((), "AchievementMake"))].iloc[0]
    assert int(empty["support_count"]) == 3
    print("[self-test] passed")


# ---------- main ----------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Build AE.9 upstream rule support/confidence and compact player-day scores.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--seq-path", default="process/2025/seq_encode.csv")
    parser.add_argument("--out-dir", default="process/2026/ae9_server1")
    parser.add_argument("--id-col", default=ID_COL_DEFAULT)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--main-k", type=int, default=10)
    parser.add_argument("--audit-k", default="10,100,1000")
    parser.add_argument("--paper-support-warning-tolerance", type=float, default=0.02)
    parser.add_argument("--stop-after", choices=("metadata", "scores"), default="scores")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    root = Path(args.project_root).resolve()
    seq_path = resolve_path(root, args.seq_path)
    out_dir = resolve_path(root, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not seq_path.exists():
        raise FileNotFoundError("Missing session sequence file: %s" % seq_path)
    header = pd.read_csv(seq_path, nrows=0).columns.tolist()
    if args.id_col not in header or "actions_str" not in header:
        raise ValueError("%s must contain %s and actions_str. Found: %s" % (seq_path, args.id_col, header))
    date_col = find_date_col(seq_path)
    k_values = sorted(set(int(x.strip()) for x in str(args.audit_k).split(",") if x.strip()))
    if args.main_k != 10:
        print("[warning] R5.44.40 paper rule set is fixed at K=10; --main-k affects exact alternative only.", flush=True)

    action_to_bit = {a: (1 << i) for i, a in enumerate(ACTIONS)}
    started = time.time()
    print("AE.9 Server-1 builder %s" % SCRIPT_VERSION, flush=True)
    print("Input: %s" % seq_path, flush=True)
    print("Output: %s" % out_dir, flush=True)
    print("Pass 1/2: reconstructing exact support/confidence from action names...", flush=True)

    stats = scan_mask_counts(
        seq_path, args.id_col, date_col, args.chunksize, action_to_bit, args.progress_every
    )
    rule_space = build_rule_space(stats, action_to_bit, include_empty=True)
    paper_selected = paper_rules_from_space(rule_space, action_to_bit)
    exact_support = select_exact(rule_space, "support", args.main_k)
    exact_conf = select_exact(rule_space, "confidence", args.main_k)

    audit, overlap, paper_audit = build_audits(rule_space, paper_selected, k_values)

    # We expose rule metadata in the schema expected by Server 2.
    metadata_path = out_dir / "ae9_rule_metadata_2011.csv"
    metadata_all_path = out_dir / "ae9_rule_metadata_all_candidates.csv"
    metadata_cols = [
        "rule_id", "antecedent", "consequent", "focal_action", "support",
        "support_count", "support_rate", "antecedent_support_count", "confidence",
        "antecedent_mask", "antecedent_size", "pseudo_empty_antecedent",
        "nonredundant_singleton", "rank_support", "rank_confidence",
        "paper_top10", "paper_rank", "paper_reported_support",
    ]
    # The dashboard metadata source contains only the nonredundant singleton
    # rules that are eligible for support/confidence ranking. Keep the complete
    # positive-support candidate universe separately for forensic auditing.
    rule_space.loc[rule_space["nonredundant_singleton"], metadata_cols].to_csv(metadata_path, index=False)
    rule_space[metadata_cols].to_csv(metadata_all_path, index=False)
    audit.to_csv(out_dir / "ae9_rule_space_audit.csv", index=False)
    overlap.to_csv(out_dir / "ae9_rule_ranking_overlap.csv", index=False)
    paper_audit.to_csv(out_dir / "ae9_paper_top10_support_audit.csv", index=False)

    # Selected rules + actual aggregation weights used in compact scores.
    selected_frames = []
    p = paper_selected.copy()
    p["variant"] = "support_equal"
    p["aggregation_weight"] = 0.1
    selected_frames.append(p)
    pw = paper_selected.copy()
    pw["variant"] = "support_weighted"
    pw["aggregation_weight"] = pw.groupby("consequent")["support_count"].transform(lambda s: s / s.sum())
    selected_frames.append(pw)
    c = exact_conf.copy()
    c["variant"] = "confidence_ranked"
    c["aggregation_weight"] = c.groupby("consequent")["rule_id"].transform(lambda s: 1.0 / len(s))
    selected_frames.append(c)
    es = exact_support.copy()
    es["variant"] = "exact_support_equal"
    es["aggregation_weight"] = es.groupby("consequent")["rule_id"].transform(lambda s: 1.0 / len(s))
    selected_frames.append(es)
    selected = pd.concat(selected_frames, ignore_index=True, sort=False)
    selected.to_csv(out_dir / "ae9_selected_rules.csv", index=False)

    worst_rel = float(paper_audit["support_rel_diff"].max()) if len(paper_audit) else np.nan
    n_over_tol = int((paper_audit["support_rel_diff"] > args.paper_support_warning_tolerance).sum()) if len(paper_audit) else 0
    k1000 = audit[audit["Requested K"].eq(1000)] if len(audit) else pd.DataFrame()
    k1000_all = bool(len(k1000) == len(FOCAL_ACTIONS) and k1000["K available"].all())

    manifest = {
        "script_version": SCRIPT_VERSION,
        "created_at_epoch": time.time(),
        "project_root": str(root),
        "input": {
            "seq_path": str(seq_path),
            "sha256": sha256_file(seq_path),
            "id_col": args.id_col,
            "date_col": date_col,
            "sessions": int(stats["n_sequences"]),
            "observed_action_tokens": stats["observed_action_tokens"],
        },
        "method": {
            "action_names_used_not_legacy_codes": True,
            "positive_confidence_screen": None,
            "focal_actions": list(FOCAL_ACTIONS),
            "candidate_actions": list(ACTIONS),
            "rule_semantics": "all antecedent items occur before a subsequent singleton consequent within the same session",
            "player_day_frequency": "number of sessions satisfying each rule",
            "nonredundancy_scope": "exact within singleton-consequent rule space",
            "paper_support_weighting_rule_set": "fixed R5.44.40 Appendix Table A10 top-10 rules",
            "confidence_sensitivity_rule_set": "top-10 confidence among positive-support nonredundant singleton-consequent candidates",
        },
        "paper_top10_integrity": {
            "max_absolute_relative_support_difference": worst_rel if np.isfinite(worst_rel) else None,
            "warning_tolerance": float(args.paper_support_warning_tolerance),
            "rules_above_tolerance": n_over_tol,
            "interpretation": "0 means exact reproduction of Table A10 session support; nonzero values should be inspected before claiming strict one-change robustness.",
        },
        "k1000": {
            "available_for_all_focal_actions_under_exact_singleton_audit": k1000_all,
            "note": "This audit follows the manuscript equation R_mk: A_-m -> a_m. If the retained historical K=1000 claim differs, inspect the candidate-universe definition before editing the response.",
        },
        "outputs": {
            "rule_metadata": str(metadata_path),
            "rule_metadata_all_candidates": str(metadata_all_path),
            "rule_space_audit": str(out_dir / "ae9_rule_space_audit.csv"),
            "ranking_overlap": str(out_dir / "ae9_rule_ranking_overlap.csv"),
            "paper_top10_support_audit": str(out_dir / "ae9_paper_top10_support_audit.csv"),
            "selected_rules": str(out_dir / "ae9_selected_rules.csv"),
        },
    }

    if args.stop_after == "metadata":
        manifest["status"] = "metadata_complete_scores_not_built"
        manifest["elapsed_seconds"] = time.time() - started
        atomic_json(out_dir / "ae9_server1_manifest.json", manifest)
        print("Stopped after metadata as requested.", flush=True)
        return 0

    print("Pass 2/2: building compact player-day action scores...", flush=True)
    score_path = out_dir / "ae9_action_scores_2011.csv.gz"
    score_info = scan_player_day_scores(
        seq_path, score_path, args.id_col, date_col, args.chunksize, action_to_bit,
        paper_selected, exact_conf, exact_support, args.progress_every,
    )
    manifest["outputs"]["action_scores"] = str(score_path)
    manifest["score_build"] = score_info
    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = time.time() - started
    atomic_json(out_dir / "ae9_server1_manifest.json", manifest)

    instructions = """AE.9 SERVER-1 -> SERVER-2 COPY INSTRUCTIONS\n\nCopy this entire directory:\n  process/2026/ae9_server1/\n\nto the SAME relative location under the Server-2 dashboard project root:\n  <Server2 dashboard root>/process/2026/ae9_server1/\n\nThe two required files are:\n  process/2026/ae9_server1/ae9_action_scores_2011.csv.gz\n  process/2026/ae9_server1/ae9_rule_metadata_2011.csv\n\nKeep the audit files beside them. The patched Server-2 config points to these\nrelative paths and the dashboard will group duplicate chunk-boundary player-days\nbefore merging with the 2011 train/holdout panels.\n"""
    (out_dir / "COPY_TO_SERVER2.txt").write_text(instructions, encoding="utf-8")

    print("Complete.", flush=True)
    print("Copy directory to Server 2: %s" % out_dir, flush=True)
    print("Required: %s" % score_path.name, flush=True)
    print("Required: %s" % metadata_path.name, flush=True)
    if n_over_tol:
        print("WARNING: %d paper top-10 rules differ from Table A10 support by > %.2f%%. Inspect ae9_paper_top10_support_audit.csv before interpreting AE.9." % (
            n_over_tol, 100.0 * args.paper_support_warning_tolerance
        ), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
