"""Audit cross-method associations using the original recalled-episode scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ITEMS = ["A1Strength", "A2Independence", "A3Efficiency", "C1Friendliness", "C2Helpfulness", "C3Connection"]
SCORES = ["Agentic", "Communal", "AgenticBeh", "CommunalBeh"]
BINARY = ["AgenticBiSur", "CommunalBiSur", "AgenticBi", "CommunalBi"]
ACTIONS = [f"Act{i}" for i in range(1, 11)]
PAIRS = ((0, 2), (0, 3), (1, 3), (1, 2))
PAIR_NAMES = ("Agency--Agentic", "Agency--Communal", "Communion--Communal", "Communion--Agentic")
SEED = 20261128


def correlation(x, y, axis=-1):
    xc = x - x.mean(axis=axis, keepdims=True)
    yc = y - y.mean(axis=axis, keepdims=True)
    denominator = np.sqrt((xc**2).sum(axis=axis)*(yc**2).sum(axis=axis))
    return np.divide((xc*yc).sum(axis=axis), denominator, where=denominator>0,
                     out=np.full_like(denominator, np.nan))


def descriptive(panel):
    rows = []
    for group, sample in (
        ("all", panel), ("MMORPG", panel.loc[panel.IsMMORPG.eq(1)]),
        ("at_least_five_mapped_tokens", panel.loc[panel.action_count.ge(5)]),
    ):
        n = len(sample)
        sampled = np.vstack([np.arange(n), np.random.default_rng(SEED).integers(n, size=(2000, n))])
        x = sample[SCORES].to_numpy(float)[sampled]
        b = sample[BINARY].to_numpy(float)[sampled]
        r = rankdata(x, axis=1)
        statistics = {
            "Spearman": [correlation(r[:, :, j], r[:, :, k]) for j, k in PAIRS],
            "Phi": [correlation(b[:, :, j], b[:, :, k]) for j, k in PAIRS],
        }
        for method, data in statistics.items():
            for pair, values in zip((*PAIR_NAMES, "Agency gap", "Communion gap"),
                                    (*data, data[0]-data[1], data[2]-data[3])):
                lo, hi = np.nanquantile(values[1:], [.025, .975])
                rows.append(dict(group=group, method=method, pair=pair, n=n, value=values[0], lo95=lo, hi95=hi))
    return pd.DataFrame(rows)


def reliability(panel, rule_path):
    from gmcmc2026.surveyProcess import ACTION_LABEL_MAP, compute_ac_from_pca_behavior

    scored = ["AgenticBeh", "CommunalBeh"]
    full = compute_ac_from_pca_behavior(panel.drop(columns=scored), rules_path=str(rule_path))
    if not np.allclose(full[scored], panel[scored], rtol=0, atol=1e-10):
        raise ValueError("Archived rule file does not replay both full recalled-episode scores")
    eligible = panel.loc[panel.action_count.ge(5)]
    early, late = (eligible.drop(columns=scored).copy() for _ in range(2))
    early[ACTIONS], late[ACTIONS] = None, None
    for index, row in eligible[ACTIONS].iterrows():
        actions = [item for item in row if ACTION_LABEL_MAP.get(str(item).strip(), [])]
        midpoint = len(actions)//2
        early.loc[index, ACTIONS[:midpoint]] = actions[:midpoint]
        late.loc[index, ACTIONS[:len(actions)-midpoint]] = actions[midpoint:]
    halves = [compute_ac_from_pca_behavior(part, rules_path=str(rule_path)) for part in (early, late)]
    rows = []
    for i, (survey, behavior) in enumerate(zip(SCORES[:2], scored)):
        items = eligible[ITEMS[3*i:3*i+3]].astype(float)
        alpha = 1.5*(1-items.var().sum()/items.sum(axis=1).var())
        split_r = halves[0][behavior].corr(halves[1][behavior])
        sb = 2*split_r/(1+split_r) if split_r > 0 else None
        raw_r = eligible[survey].corr(eligible[behavior])
        adjusted = raw_r/np.sqrt(alpha*sb) if sb is not None and alpha > 0 else None
        rows.append(dict(trait=survey, n=len(eligible), alpha=alpha, split_r=split_r,
                         spearman_brown=sb, observed=raw_r, disattenuated=adjusted))
    return rows


def run(config):
    (Path(config["output_root"]) / "round3").mkdir(parents=True, exist_ok=True)

    from gmcmc2026.surveyProcess import ACTION_LABEL_MAP

    root, output = (Path(config[key]) for key in ("input_root", "output_root"))
    panel = pd.read_csv(root / "VT1.csv",float_precision="round_trip")
    panel["action_count"] = panel[ACTIONS].apply(
        lambda column: column.map(lambda value: len(ACTION_LABEL_MAP.get(str(value).strip(), [])))
    ).sum(axis=1)
    if panel[[*ITEMS, *SCORES, *BINARY]].isna().any().any() or len(panel) != 414:
        raise ValueError("Expected 414 complete Validation Test 1 scores")
    descriptive_path = output / "round3" / "Round3_Validation1_observed.csv"
    descriptive(panel).to_csv(descriptive_path, index=False)
    reliability_rows = reliability(panel, root / "rules.xlsx")
    import json
    checks = {
        "reliability_sample": {
            "criterion": "At least five coded actions, excluding the initial Login. The combined social and guild response counts as two actions.",
            "n": int(panel.action_count.ge(5).sum()),
        },
        "reliability": reliability_rows,
    }
    (output / "round3/VT1_checks.json").write_text(json.dumps(checks), encoding="utf-8")
