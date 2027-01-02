"""Replay the five 2018 action scores from restricted session sequences."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["characterid", "date"]
PC = ["PCA0_7d", "PCA1_7d"]
INDICATORS = ["PCA0_Bi_7d", "PCA1_Bi_7d"]


def occurrences(seq, pattern):
    length = len(pattern)
    matches = pos = 0
    while pos + length <= len(seq):
        if seq[pos:pos + length] == pattern:
            matches += 1
            pos += length
        else:
            pos += 1
    return matches


def count_sessions(sessions, rules, actions):
    # The direct row has unit weight. Select nine other rows by session support.
    selected = {}
    for action in actions:
        group = rules.loc[rules.consequent == action]
        direct = group[group.antecedent == action]
        assert len(direct) == 1 and direct.conf.iat[0] == 1
        top = group[group.antecedent != action].nlargest(9, "sup")
        assert len(top) == 9
        selected[action] = [(r.antecedent.split(",") + [action], r.conf)
                            for r in top.itertuples()]
    totals = {}
    for cid, date, sequence in sessions[["characterid", "day", "actions_str"]].itertuples(index=False, name=None):
        seq = sequence.split()
        n = Counter(seq)
        row = totals.setdefault((cid, date), [0.] * len(actions))
        for j, action in enumerate(actions):
            if not n[action]:
                continue
            value = float(n[action])
            for pattern, weight in selected[action]:
                matches = occurrences(seq, pattern)
                value += matches * weight
            row[j] += value
    daily = pd.DataFrame.from_dict(totals, orient="index", columns=actions)
    daily.index = pd.MultiIndex.from_tuples(daily.index, names=KEYS)
    return daily


def lagged_counts(panel, daily):
    grid = panel[KEYS].sort_values(KEYS)
    start = pd.Timestamp(panel.date.min()) - pd.Timedelta(days=7)
    dates = pd.date_range(start, panel.date.max()).strftime("%Y-%m-%d")
    index = pd.MultiIndex.from_product([sorted(panel.characterid.unique()), dates], names=KEYS)
    x = daily.reindex(index, fill_value=0.)
    lagged = x.groupby(level=0).transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).sum()).fillna(0.)
    lagged = lagged.reindex(pd.MultiIndex.from_frame(grid))
    return lagged.to_numpy()


def scores(panel, daily, projection):
    # Store seven-day totals relative to the zero-count baseline. This common
    # change of origin and scale leaves cohort mean splits unchanged and uses
    # the same units as the frozen training thresholds in transfer_basis.csv.
    values = lagged_counts(panel, daily)
    weights = projection[["PC1", "PC2"]].div(projection.scale, axis=0)
    projected = pd.DataFrame(values @ weights.to_numpy(), index=panel.sort_values(KEYS).index, columns=PC)
    return projected.reindex(panel.index)



def benchmark(panel, daily, training, weights):
    # The benchmark uses all nine action groups without rounding, as in 2011.
    # Training days and component signs follow tasks/pca.py.
    columns = list(weights.index)
    actions = [name.removeprefix("rule__").removesuffix("_lag7") for name in columns]
    x = lagged_counts(panel, daily[actions])
    fit = training.loc[training.date <= "2011-01-27", columns]
    fit = fit.fillna(fit.median())
    return ((x - fit.mean().values) / fit.std(ddof=0).values) @ weights.to_numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("--all-rules", type=Path, help="Restricted 2011 rule dictionary for all nine actions")
    args = parser.parse_args()
    def read(name):
        return pd.read_csv(args.data / name, dtype={"characterid": str}, float_precision="round_trip")
    cohort = read("cohort2018.csv")
    basis = read("projection.csv").set_index("Unnamed: 0")
    sessions = pd.read_csv(args.sessions, dtype={"characterid": str})
    # One unit per focal action plus nine confidence-weighted adjacent patterns.
    # Discard the fractional part only after summing across sessions each day.
    daily = np.floor(count_sessions(sessions, read("field_rules.csv"), list(basis.index)))
    result = scores(cohort, daily, basis)
    delta = (result - cohort[PC]).abs().max()
    print("Sessions, cohort days, maximum absolute errors", len(sessions), len(result), delta.to_list())
    np.testing.assert_allclose(result, cohort[PC], atol=2e-6, rtol=0)
    np.testing.assert_array_equal((result > result.mean()).values, cohort[INDICATORS].values)
    print("Both mean splits verified")

    if args.all_rules:
        weights = pd.read_csv(Path(__file__).resolve().parents[1] / "output/2026/pca_loadings.csv", index_col=0)
        rules = pd.read_csv(args.all_rules, float_precision="round_trip")
        actions = [n.removeprefix("rule__").removesuffix("_lag7") for n in weights.index]
        daily = count_sessions(sessions, rules, actions)
        transfer = read("transfer2018.csv")
        replay = benchmark(transfer, daily, read("forecast_rules.csv"), weights)
        np.testing.assert_allclose(replay, transfer[["DD_PC1", "DD_PC2"]], rtol=0, atol=1e-7)
        print("Both data-driven components verified")
