"""Memory-bounded, exact Server-1 GuildJoin singleton-consequent rule audit.

This replaces an unsafe full-database SPMF/TNS sensitivity run. It does NOT run
Java, does NOT rerun TNS, and never changes process/2025 outputs.

Usage (from Server 1 project root):
    python check_guildjoin_tns_minconf.py --minconf 0.01
    python check_guildjoin_tns_minconf.py --run --minconf 0.01
    python check_guildjoin_tns_minconf.py --minconf 0.01 --max-rows 100000

--run is retained ONLY for compatibility with the previous diagnostic command.
It now performs the same bounded-memory Python audit and never invokes Java.

Definitions for singleton consequent GuildJoin and an antecedent SET X:
  antecedent support = sequences containing all of X (any order)
  rule support       = sequences with all of X BEFORE a GuildJoin occurrence
  confidence         = rule support / antecedent support.

For repeated GuildJoin events, at least one matching occurrence exists exactly
when all antecedents occur before the LAST GuildJoin in the sequence.
Each sequence votes at most once per rule. This precisely enumerates the
indicated rule family, but it does NOT reproduce TNS global top-k or its
non-redundancy heuristic.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Map from the user-provided process-v3.py; GuildJoin (6) is distinct from PVP (3).
ACTION_ID = {
    "Login": 1, "PVE": 2, "PVP": 3, "Trade": 4, "FriendMake": 5,
    "GuildJoin": 6, "SkillChange": 7, "Levelup": 8,
    "AchievementMake": 9, "QuestComplete": 10, "Logout": 11,
}
TARGET = "GuildJoin"
ANTECEDENT_ITEMS = tuple(a for a in ACTION_ID if a != TARGET)
ITEM_TO_BIT = {name: (1 << i) for i, name in enumerate(ANTECEDENT_ITEMS)}
BIT_TO_NAME = {i: name for i, name in enumerate(ANTECEDENT_ITEMS)}
SIZE = 1 << len(ANTECEDENT_ITEMS)
RULE_RE = re.compile(r"^\s*([\d,\s]+?)\s*==>\s*([\d,\s]+?)\s*#SUP:\s*(\d+)\s*#CONF:\s*([\d.eE+-]+)")
EXPECTED = {"rows": 10348072, "guild_sequences": 31287,
            "friend_achievement_antecedent": 299167,
            "friend_achievement_to_guild": 5803}


def raise_csv_limit():
    cap = sys.maxsize
    while True:
        try:
            csv.field_size_limit(cap)
            return
        except OverflowError:
            cap //= 10


def superset_sums(hist):
    """SOS dynamic programming: counts of rows whose bitmask contains X."""
    totals = list(hist)
    for bit in range(len(ANTECEDENT_ITEMS)):
        b = 1 << bit
        for mask in range(SIZE):
            if not mask & b:
                totals[mask] += totals[mask | b]
    return totals


def sequence_masks(actions):
    """Return (all-actions mask, before-last-Guild mask, has-Guild, has-PVP)."""
    full = 0
    before_last = 0
    has_guild = False
    has_pvp = False
    unknown = set()
    for action in actions:
        if action == TARGET:
            has_guild = True
            before_last = full
        else:
            bit = ITEM_TO_BIT.get(action)
            if bit is None:
                unknown.add(action)
            else:
                full |= bit
                if action == "PVP":
                    has_pvp = True
    return full, before_last, has_guild, has_pvp, unknown


def check_code_alignment(row, actions):
    """Validate existing v3 numeric encoding, including GuildJoin and PVP."""
    encoded = (row.get("actions_code_str") or "").split()
    actual_codes = [part for part in encoded if part not in ("-1", "-2")]
    expected_codes = [str(ACTION_ID[name]) for name in actions if name in ACTION_ID]
    return actual_codes == expected_codes


def scan_csv(path, max_rows=0, code_check="guild-pvp", progress_every=1000000):
    raise_csv_limit()
    all_masks = [0] * SIZE
    before_guild_masks = [0] * SIZE
    unknown = Counter()
    rows = guild_sequences = pvp_sequences = both_sequences = 0
    code_rows_checked = code_mismatches = 0
    first_bad_rows = []
    columns = None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if "actions_str" not in columns:
            raise ValueError(f"Required CSV column actions_str missing: {columns}")
        if code_check != "none" and "actions_code_str" not in columns:
            raise ValueError("Cannot check code alignment without actions_code_str column")
        for row in reader:
            actions = (row.get("actions_str") or "").split()
            full, prefix, guild, pvp, bad = sequence_masks(actions)
            all_masks[full] += 1
            if guild:
                guild_sequences += 1
                before_guild_masks[prefix] += 1
            if pvp:
                pvp_sequences += 1
            if guild and pvp:
                both_sequences += 1
            for name in bad:
                unknown[name] += 1
            rows += 1
            validate = (code_check == "all" or
                        code_check == "guild-pvp" and (guild or pvp or rows <= 2000))
            if validate:
                code_rows_checked += 1
                if not check_code_alignment(row, actions):
                    code_mismatches += 1
                    if len(first_bad_rows) < 8:
                        first_bad_rows.append(rows)
            if progress_every and rows % progress_every == 0:
                print(f"[scan] {rows:,} sequences, GuildJoin={guild_sequences:,}, "
                      f"PVP={pvp_sequences:,}, code mismatches={code_mismatches}", flush=True)
            if max_rows and rows >= max_rows:
                break
    return {
        "rows": rows, "guild_sequences": guild_sequences,
        "pvp_sequences": pvp_sequences, "both_sequences": both_sequences,
        "code_rows_checked": code_rows_checked, "code_mismatches": code_mismatches,
        "first_bad_rows": first_bad_rows, "unknown_actions": dict(unknown),
        "all_masks": all_masks, "before_guild_masks": before_guild_masks,
        "csv_columns": columns, "full_data": max_rows == 0,
    }


def enumerate_rules(scan, max_antecedent=3, minconf=0.01):
    all_sup = superset_sums(scan["all_masks"])
    true_sup = superset_sums(scan["before_guild_masks"])
    rules = []
    for k in range(1, min(max_antecedent, len(ANTECEDENT_ITEMS)) + 1):
        for idxs in itertools.combinations(range(len(ANTECEDENT_ITEMS)), k):
            mask = sum(1 << j for j in idxs)
            denom, supp = all_sup[mask], true_sup[mask]
            if denom <= 0:
                continue
            conf = supp / denom
            rules.append({
                "antecedent": ",".join(BIT_TO_NAME[j] for j in idxs),
                "antecedent_codes": ",".join(str(ACTION_ID[BIT_TO_NAME[j]]) for j in idxs),
                "consequent": TARGET, "consequent_code": ACTION_ID[TARGET],
                "antecedent_support": denom, "support": supp,
                "confidence": conf,
                "meets_0p1": supp > 0 and conf >= 0.1 - 1e-12,
                "meets_requested_minconf": supp > 0 and conf >= minconf - 1e-12,
            })
    rules.sort(key=lambda r: (-r["support"], -r["confidence"], r["antecedent_codes"]))
    return rules


def inspect_original_tns(path):
    if not path.is_file():
        return {"exists": False, "path": str(path)}
    support = []
    n = guild = 0
    with path.open("r", encoding="utf-8-sig") as f:
        for row in f:
            m = RULE_RE.match(row)
            if m:
                n += 1
                consequent = [x.strip() for x in m.group(2).split(",") if x.strip()]
                if consequent == [str(ACTION_ID[TARGET])]:
                    guild += 1
                support.append(int(m.group(3)))
    return {"exists": True, "path": str(path), "rule_lines_parsed": n,
            "guildjoin_consequents": guild,
            "min_reported_support": min(support) if support else None,
            "max_reported_support": max(support) if support else None}


def write_outputs(root, scan, rules, tns, minconf, max_antecedent, custom_dir=None):
    outdir = (Path(custom_dir) if custom_dir else
              root / "process" / "2026" / "guildjoin_tns_minconf_sensitivity")
    outdir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "GUILDJOIN_EXACT_" + now
    k = 1
    while (outdir / (prefix + "_audit.json")).exists():
        k += 1
        prefix = f"GUILDJOIN_EXACT_{now}_{k}"
    rows_path = outdir / (prefix + "_candidates.csv")
    keys = ["antecedent", "antecedent_codes", "consequent", "consequent_code",
            "antecedent_support", "support", "confidence", "meets_0p1",
            "meets_requested_minconf"]
    with rows_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rules)
    target = next((r for r in rules
                   if set(r["antecedent"].split(",")) == {"FriendMake", "AchievementMake"}), None)
    has_01 = [r for r in rules if r["meets_0p1"]]
    has_requested = [r for r in rules if r["meets_requested_minconf"]]
    nonzero = [r for r in rules if r["support"] > 0]
    expectations = {key: {"observed": scan[key], "historical_expected": expected,
                          "matches": scan[key] == expected}
                    for key, expected in EXPECTED.items() if key in scan}
    expectations["friend_achievement_antecedent"] = {
        "observed": target["antecedent_support"] if target else None,
        "historical_expected": EXPECTED["friend_achievement_antecedent"],
        "matches": (target is not None and target["antecedent_support"] == EXPECTED["friend_achievement_antecedent"]),
    }
    expectations["friend_achievement_to_guild"] = {
        "observed": target["support"] if target else None,
        "historical_expected": EXPECTED["friend_achievement_to_guild"],
        "matches": (target is not None and target["support"] == EXPECTED["friend_achievement_to_guild"]),
    }
    public_scan = {key: value for key, value in scan.items()
                   if key not in {"all_masks", "before_guild_masks"}}
    report = {
        "audit_type": "exact_singleton_GuildJoin_consequent_not_TNS",
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(),
        "csv_path": str(root / "process/2025/seq_encode.csv"),
        "data": public_scan, "original_tns": tns,
        "parameters": {"max_antecedent": max_antecedent, "minconf_tested": minconf,
                       "TNS_has_not_been_rerun": True},
        "candidate_count_total": len(rules), "candidate_count_support_positive": len(nonzero),
        "candidate_count_conf_ge_0p1": len(has_01),
        "candidate_count_conf_ge_requested": len(has_requested),
        "maximum_candidate_confidence": max((r["confidence"] for r in nonzero), default=None),
        "highest_support_positive_candidates": nonzero[:20],
        "highest_support_conf_ge_0p1": has_01[:20],
        "highest_support_conf_ge_requested": has_requested[:20],
        "friend_achievement_to_guild": target,
        "historic_reconstruction_check": expectations if scan["full_data"] else "partial scan; historic full-count comparison not applicable",
        "caveat": "Exact for singleton GuildJoin consequent and antecedent sets of size <= max_antecedent on these sequences; NOT a TNS top-K/nonredundancy output. Do not replace focal rules automatically.",
    }
    path = outdir / (prefix + "_audit.json")
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = outdir / (prefix + "_FOR_CHATGPT.txt")
    lines = [
        "SERVER 1 GUILDJOIN TARGETED EXACT AUDIT (NO JAVA / NO TNS RERUN)",
        "Full-data: " + str(scan["full_data"]),
        "Input sequences: " + f"{scan['rows']:,}",
        "GuildJoin sequences: " + f"{scan['guild_sequences']:,}",
        "PVP sequences: " + f"{scan['pvp_sequences']:,}",
        "GuildJoin+PVP sequences: " + f"{scan['both_sequences']:,}",
        "V3 code-alignment rows checked: " + str(scan["code_rows_checked"]),
        "V3 code-alignment mismatches: " + str(scan["code_mismatches"]),
        "Missing/other action names: " + str(scan["unknown_actions"]),
        "Original TNS: " + str(tns),
        f"Target antecedent max length: {max_antecedent}",
        "Candidate rules with support>0: " + str(len(nonzero)),
        "Candidate rules with confidence>=0.1: " + str(len(has_01)),
        f"Candidate rules with confidence>={minconf:g}: {len(has_requested)}",
        "Maximum candidate confidence: " + str(report["maximum_candidate_confidence"]),
        "FriendMake,AchievementMake ==> GuildJoin: " + str(target),
        "Top 12 candidates meeting requested confidence:",
    ]
    for r in has_requested[:12]:
        lines.append(f"  {r['antecedent']} ==> GuildJoin  #SUP:{r['support']}  #CONF:{r['confidence']:.8f}  antecedent-support:{r['antecedent_support']}")
    lines += ["", "IMPORTANT: This is exact targeted rule enumeration, not global top-K TNS or its nonredundancy selection.",
              "Copy this entire TXT content into ChatGPT to decide whether further mining or methodological changes are necessary."]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, rows_path, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--csv", default="process/2025/seq_encode.csv")
    ap.add_argument("--original-tns", default="process/2025/spmf_out/TNS_output.txt")
    ap.add_argument("--minconf", type=float, default=.01)
    ap.add_argument("--max-antecedent", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=0, help="Debug subset only; 0 scans all rows")
    ap.add_argument("--code-check", choices=["guild-pvp", "all", "none"], default="guild-pvp")
    ap.add_argument("--progress-every", type=int, default=1000000)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--run", action="store_true", help="Compatibility with old command; does not run Java")
    ap.add_argument("--k", type=int, default=1000, help="Legacy compatibility; TNS K does not apply to exact audit")
    ap.add_argument("--heap-gb", type=int, default=4, help="Legacy compatibility; ignored, as Java is not run")
    args = ap.parse_args(argv)
    if not 0 <= args.minconf <= 1:
        ap.error("--minconf must be in [0,1]")
    if args.max_antecedent < 1 or args.max_antecedent > 10:
        ap.error("--max-antecedent must be 1..10")
    if args.max_rows < 0:
        ap.error("--max-rows must be >=0")
    root = Path(args.root).resolve()
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    if not csv_path.is_file():
        ap.error(f"Input CSV does not exist: {csv_path}")
    original = Path(args.original_tns)
    if not original.is_absolute():
        original = root / original
    if args.run:
        print("[SAFE CHANGE] --run is now a backward-compatible alias for exact Python enumeration. NO JAVA/TNS is launched.")
    print("[START] Exact singleton-consequent GuildJoin audit; O(2^10) RAM, zero JVM.", flush=True)
    print("[INPUT]", csv_path, flush=True)
    scan = scan_csv(csv_path, args.max_rows, args.code_check, args.progress_every)
    rules = enumerate_rules(scan, args.max_antecedent, args.minconf)
    tns = inspect_original_tns(original)
    out = write_outputs(root, scan, rules, tns, args.minconf, args.max_antecedent, args.output_dir)
    print(f"[DONE] Rows={scan['rows']:,}; GuildJoin={scan['guild_sequences']:,}; code-mismatches={scan['code_mismatches']}")
    print("[DONE] Candidates with conf >=0.1:", sum(r["meets_0p1"] for r in rules))
    print(f"[DONE] Candidates with conf >={args.minconf:g}:", sum(r["meets_requested_minconf"] for r in rules))
    for label, path in zip(["Audit JSON", "Rule candidates CSV", "Copy-to-ChatGPT TXT"], out):
        print("[OUTPUT]", label + ":", path)
    if scan["code_mismatches"]:
        print("[WARNING] V3 encoding mismatch detected; do not use rules until input is fixed.")
    print("[IMPORTANT] NO TNS remine performed; results are not the TNS nonredundant Top-K rule set.")
    return out


if __name__ == "__main__":
    main()
