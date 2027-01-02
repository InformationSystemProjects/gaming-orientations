"""Restricted Server 1 steps for the 2011 sequence measures and Table A4a."""
import argparse
import re
import subprocess
from pathlib import Path

import pandas as pd

ACTION_ID = {
    "Login": 1,
    "PVE": 2,
    "PVP": 3,
    "Trade": 4,
    "FriendMake": 5,
    "GuildJoin": 6,
    "SkillChange": 7,
    "Levelup": 8,
    "AchievementMake": 9,
    "QuestComplete": 10,
    "Logout": 11
}
DEFAULT_ID2ACTION = {v: k for k, v in ACTION_ID.items()}
USE_SUPPORT_WEIGHTING = True
FOCAL = ["AchievementMake", "FriendMake", "GuildJoin", "Levelup", "PVE"]


def sample_and_fetch_sequences(connection):
    """Keep the complete 2011 action extract used for session mining."""
    events = pd.read_sql_query("""
        SELECT characterid, starttime, actiontype
        FROM dbo.sequence_1101_clean
        WHERE actiontype <> 'FatigueChange'
          AND starttime >= '2011-01-01' AND starttime < '2012-01-01'
    """, connection)
    if events.empty or events.characterid.isna().any():
        raise ValueError("Expected field events with character IDs")
    events["characterid"] = events.characterid.astype(str)
    return events, events.characterid.unique()


def fetch_party_size_from_ids(connection, selected_id):
    """Read the sizes of PvE parties for characters in the field extract."""
    stages = pd.read_sql_query("""
        SELECT l.characterid, l.stagestartdate, p.partysize
        FROM dbo.dn_stagelog_3m AS l
        LEFT JOIN dbo.dn_stagelog_3m_partysize AS p
          ON l.stagestartid = p.stagestartid
         AND l.stagestartdate = p.stagestartdate
        WHERE l.stagestartdate >= '2011-01-01' AND l.stagestartdate < '2011-02-01'
    """, connection)
    stages["characterid"] = stages.characterid.astype(str)
    stages = stages.loc[stages.characterid.isin(selected_id)].copy()
    stages["date"] = pd.to_datetime(stages.stagestartdate).dt.strftime("%Y-%m-%d")
    return stages.groupby(["characterid", "date"]).partysize.mean()


def merge_sequence_with_partysize(events, sizes, source, inputs):
    """Use party sizes on the recorded team days and keep PvE unsplit in the sequences."""
    import numpy as np
    panel = pd.read_csv(inputs / "panel.csv", dtype={"characterid": str},
                        usecols=["characterid", "date", "pve_group", "pve_party_mean"])
    recorded = panel.join(sizes, on=["characterid", "date"], validate="1:1")
    size = recorded.partysize.where(recorded.pve_group.eq(1), 1.)
    np.testing.assert_allclose(size, recorded.pve_party_mean, atol=2e-6, rtol=0, equal_nan=False)
    events["starttime"] = pd.to_datetime(events.starttime)
    events.sort_values(["characterid", "starttime"], inplace=True, kind="stable")
    events.to_csv(source / "sequence2.csv", index=False)


def build_spmf_sequences(in_dir="process/2025", seq2_file="sequence2.csv"):
    """Split within character and calendar day. Keep login and omit logout."""
    base = Path(in_dir)
    df = pd.read_csv(base / seq2_file, dtype={"characterid": str},
                     usecols=["characterid", "starttime", "actiontype"])
    df = df.loc[df.actiontype.isin(ACTION_ID)].copy()
    df["starttime"] = pd.to_datetime(df.starttime)
    df["day"] = df.starttime.dt.date
    df = df.sort_values(["characterid", "day", "starttime"], kind="stable")
    df["session_id"] = df.actiontype.eq("Login").groupby([df.characterid, df.day]).cumsum()
    sessions = (df.loc[df.actiontype.ne("Logout")]
                .groupby(["characterid", "day", "session_id"]).actiontype
                .agg(" ".join).rename("actions_str").reset_index())
    def encode(seq):
        return " -1 ".join(str(ACTION_ID[a]) for a in seq.split()) + " -1 -2"
    sessions["actions_code_str"] = sessions.actions_str.map(encode)
    sessions.to_csv(base / "seq_encode.csv", index=False)
    with (base / "seq_encode.txt").open("w", encoding="utf-8") as stream:
        for row in sessions.actions_code_str:
            stream.write(row + "\n")
    return sessions


def run_spmf(base, jar):
    """TNS parameters in Section 4.2, in SPMF argument order."""
    folder = base / "spmf_out"
    folder.mkdir(exist_ok=True)
    result = folder / "TNS_output.txt"
    subprocess.run(["java", "-Xmx128G", "-jar", str(jar), "run", "TNS",
                    str(base / "seq_encode.txt"), str(result),
                    "2000", "0.001", "3", "3", "1"], check=True)
    return result


def parse_spmf_rules_to_df(txt_path, out_path):
    id2action = DEFAULT_ID2ACTION
    pat = re.compile(
        r"^\s*([0-9,\s]+)\s*==>\s*([0-9]+)\s*#SUP:\s*([0-9]+)\s*#CONF:\s*([0-9.]+)",
        re.IGNORECASE
    )

    rows = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ante_raw, cons_raw, sup_raw, conf_raw = m.groups()

            ante_ids = [int(x) for x in ante_raw.replace(" ", "").split(",") if x != ""]
            ante_names = [id2action.get(i, str(i)) for i in ante_ids]
            antecedent = ",".join(ante_names)

            cons_id = int(cons_raw)
            consequent = id2action.get(cons_id, cons_raw)

            rows.append({
                "antecedent": antecedent,
                "consequent": consequent,
                "sup": int(sup_raw),
                "conf": float(conf_raw),
            })

    df = pd.DataFrame(rows, columns=["antecedent", "consequent", "sup", "conf"])
    df = df[df['sup'] > 30]

    # Direct occurrences always have weight one. The marker only fixes row order.
    direct = pd.DataFrame([(key, key, 10_000_000, 1.) for key in ACTION_ID],
                          columns=df.columns)
    rules = pd.concat([df, direct], ignore_index=True)
    rules.to_excel(out_path, index=False)
    return rules


def build_session_rule_count(in_dir="process/2025", export_daily=False):
    """Confidence counts use the full rule dictionary. A4a exports the 45 match counts."""
    seq_csv, rules_xlsx = "seq_encode.csv", "rules.xlsx"
    cid_col, day_col, sess_col = "characterid", "day", "session_id"
    n_rules = 10
    def count_adjacent_ante_then_cons(seq_list, ante_list, cons_list):
        """Count nonoverlapping adjacent matches of the entire rule."""
        cons_list = cons_list or []
        if not ante_list or not seq_list:
            return 0
        L = len(ante_list) + len(cons_list)
        if L == 0:
            return 0
        n = len(seq_list)
        cnt, i = 0, 0
        while i <= n - L:
            if (seq_list[i:i+len(ante_list)] == ante_list and
                (len(cons_list) == 0 or seq_list[i+len(ante_list):i+L] == cons_list)):
                cnt += 1
                i += L
            else:
                i += 1
        return cnt

    base = Path(in_dir)
    rules = pd.read_excel(base / rules_xlsx)
    def parse_tokens(cell):
        if isinstance(cell, (list, tuple)):
            return [str(x).strip() for x in cell if str(x).strip() != ""]
        return [x.strip() for x in str(cell).split(",") if x.strip() != ""]

    rules["sup"] = pd.to_numeric(rules.get("sup", pd.NA), errors="coerce")
    rules["conf"] = pd.to_numeric(rules.get("conf", pd.NA), errors="coerce")
    rules = rules.dropna(subset=["consequent", "antecedent", "sup", "conf"]).copy()

    rules["ante_list"] = rules["antecedent"].apply(parse_tokens)
    rules["cons_list"] = rules["consequent"].apply(parse_tokens)

    rules_top = (
        rules.sort_values(["consequent", "sup"], ascending=[True, False])
             .groupby("consequent", as_index=False, group_keys=False)
             .head(n_rules)
             .reset_index(drop=True)
    )

    if export_daily:
        import csv, gzip
        from itertools import groupby
        focal = FOCAL
        selected = rules_top[rules_top["consequent"].isin(focal)]
        groups = []
        for action in focal:
            part = selected[selected["consequent"] == action]
            other = part[part["antecedent"] != action]
            if len(part) != 10 or len(other) != 9:
                raise ValueError("Expected session IDs and nine rules plus one direct count per action")
            groups.append((action, [(r.ante_list, int(r.sup)) for r in other.itertuples()]))
        header = [cid_col, day_col] + focal
        for action, patterns in groups:
            header += ["direct__" + action] + ["__".join(ante + [action]) for ante, _ in patterns]
        target = base / "user_day_rule_counts_support.csv.gz"
        if target.exists():
            raise FileExistsError(target)
        partial = target.with_suffix(".gz.partial")
        with open(base / seq_csv, encoding="utf-8-sig", newline="") as src, \
                gzip.open(partial, "wt", encoding="utf-8", newline="", compresslevel=2) as dst:
            writer = csv.writer(dst)
            writer.writerow(header)
            key = lambda r: (r[cid_col], r[day_col])
            for player_day, rows in groupby(csv.DictReader(src), key):
                sessions = [r["actions_str"].split() for r in rows]
                scores, counts = [], []
                for action, patterns in groups:
                    own = sum(s.count(action) for s in sessions)
                    hits = [sum(count_adjacent_ante_then_cons(s, ante, [action]) for s in sessions)
                            for ante, _ in patterns] if own else [0] * len(patterns)
                    counts.extend([own, *hits])
                    # Use integer arithmetic and truncate only after summing the day.
                    numerator = sum(n * sup for n, (_, sup) in zip(hits, patterns))
                    scores.append(own + numerator // sum(sup for _, sup in patterns))
                writer.writerow([*player_day, *scores, *counts])
        partial.rename(target)
        print("AE-9:", target)
        return

    # Keep fractional contributions for the nine-group benchmark. Truncate
    # only after aggregating a full day for the five orientation measures.
    rules_by_cons = {}
    for rule in rules_top.itertuples():
        if rule.consequent in ("Login", "Logout"):
            continue
        rules_by_cons.setdefault(rule.consequent, []).append(
            (rule.ante_list, rule.cons_list, float(rule.conf)))
    keys = [cid_col, day_col, sess_col]
    with (base / "session_rule_count.csv").open("w", encoding="utf-8", newline="") as output:
        import csv
        writer = csv.writer(output)
        writer.writerow(keys + ["consequent", "count"])
        for block in pd.read_csv(base / seq_csv, dtype={cid_col:str}, chunksize=50000):
            for cid, date, session, seq in block[keys + ["actions_str"]].itertuples(index=False, name=None):
                actions = seq.split()
                for action, patterns in rules_by_cons.items():
                    total = 0.
                    for ante, cons, weight in patterns:
                        if ante == cons:
                            matches = actions.count(action)
                        else:
                            matches = count_adjacent_ante_then_cons(actions, ante, cons)
                        total += matches * weight
                    writer.writerow([cid, date, session, action, total])


def aggregate_rule_counts_by_consequent(in_dir="process/2025"):
    """Collapse complete character-days, preserving the two required precisions."""
    base = Path(in_dir)
    keys = ["characterid", "day"]
    parts = []
    pending = None
    def collapse(frame):
        return frame.groupby(keys + ["consequent"], sort=False)["count"].sum().unstack(fill_value=0)
    for block in pd.read_csv(base / "session_rule_count.csv", dtype={"characterid":str},
                             chunksize=500000):
        if pending is not None:
            block = pd.concat([pending, block], ignore_index=True)
        last = block.characterid.eq(block.characterid.iat[-1]) & block.day.eq(block.day.iat[-1])
        if (~last).any():
            parts.append(collapse(block.loc[~last]))
        pending = block.loc[last].copy()
    parts.append(collapse(pending))
    daily = pd.concat(parts, verify_integrity=True).sort_index().fillna(0.)
    daily[FOCAL].astype("int64").to_csv(base / "user_day_rule_counts.csv")
    return daily


def field_inputs(base, daily, target):
    """Produce the inputs consumed by measurement.py and calendar_scores.py."""
    from calendar_scores import fit_projection
    rules = pd.read_excel(base / "rules.xlsx")
    rules.loc[rules.consequent.isin(FOCAL), ["antecedent", "consequent", "sup", "conf"]].to_csv(target / "field_rules.csv", index=False)
    counts = {key:0 for key in FOCAL}
    for chunk in pd.read_csv(base / "seq_encode.csv", usecols=["actions_str"], chunksize=100000):
        for seq in chunk.actions_str:
            for action in set(seq.split()).intersection(counts):
                counts[action] += 1
    pd.DataFrame(counts.items(), columns=["action","sessions"]).to_csv(
        target / "session_counts.csv", index=False)
    scores = daily[FOCAL].astype("int64").rename_axis(columns=None)
    fit_projection(scores).to_csv(target / "projection.csv")
    scores.corr().to_csv(target / "rule_correlation.csv")
    # Histories in Figure 3 extend back ten days from January 17.
    keys = pd.concat([pd.read_csv(target / name, usecols=["characterid"],
                                 dtype={"characterid":str}) for name in ("panel.csv","forecast.csv")])
    rows = scores.reset_index().rename(columns={"day":"date"})
    keep = rows.characterid.isin(keys.characterid) & rows.date.between("2011-01-07","2011-01-30")
    rows.loc[keep].to_csv(target / "rule_days.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("process/2025"))
    parser.add_argument("--from-db", action="store_true",
                        help="Read the source logs with the configured Server 1 DSN before mining")
    parser.add_argument("--mine", type=Path, metavar="SPMF_JAR",
                        help="Build sessions and field rules from sequence2.csv")
    parser.add_argument("--confidence", type=Path, metavar="INPUT_DIR",
                        help="Build main measures using the private panel.csv and forecast.csv")
    args = parser.parse_args()
    if args.from_db:
        if not args.mine or not args.confidence:
            parser.error("--from-db requires --mine and --confidence")
        import os
        from contextlib import closing
        import pyodbc
        args.source.mkdir(parents=True, exist_ok=True)
        with closing(pyodbc.connect("DSN=" + os.environ["GAMING_SERVER1_DSN"])) as connection:
            seq, selected_id = sample_and_fetch_sequences(connection)
            party_size = fetch_party_size_from_ids(connection, selected_id)
        merge_sequence_with_partysize(seq, party_size, args.source, args.confidence)
        del seq, selected_id, party_size
    if args.mine:
        build_spmf_sequences(args.source)
        parse_spmf_rules_to_df(run_spmf(args.source, args.mine), args.source / "rules.xlsx")
    if args.confidence or not USE_SUPPORT_WEIGHTING:
        build_session_rule_count(args.source)
        daily = aggregate_rule_counts_by_consequent(args.source)
        if args.confidence:
            from build_se1_benchmark_v3 import forecast_rules
            field_inputs(args.source, daily, args.confidence)
            forecast_rules(daily, args.confidence)
        del daily
    if USE_SUPPORT_WEIGHTING and (args.from_db or not args.confidence):
        build_session_rule_count(args.source, export_daily=True)


if __name__ == "__main__":
    main()
