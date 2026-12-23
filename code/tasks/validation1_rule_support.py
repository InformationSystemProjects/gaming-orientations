"""Count genuine sequential matches in the retained recalled episodes."""

from pathlib import Path

import pandas as pd

from locations import inputs
from gmcmc2026.surveyProcess import ACTION_LABEL_MAP, _parse_tokens, build_survey_seq_df, count_adjacent_ante_then_cons


ROOT = Path(__file__).resolve().parents[1]
FOCAL = {"AchievementMake", "FriendMake", "GuildJoin", "Levelup", "PVE"}


def run():
    sample = pd.read_csv(inputs / "VT1.csv")
    rules = pd.read_excel(inputs / "rules.xlsx").dropna(subset=["antecedent", "consequent", "sup", "conf"])
    rules = rules.sort_values(["consequent", "sup"], ascending=[True, False]).groupby("consequent").head(10)
    patterns = []
    for record in rules.itertuples():
        before, after = _parse_tokens(record.antecedent), _parse_tokens(record.consequent)
        if len(after) == 1 and after[0] in FOCAL and before != after:
            patterns.append((before, after))
    sequences = build_survey_seq_df(sample)
    ids = sequences["UserId"].astype(str)
    matched = {key for key, sequence in zip(ids, sequences.actions_str) if any(
        count_adjacent_ante_then_cons(sequence.split(), before, after) > 0 for before, after in patterns)}
    rows = []
    for label, data in (("All", sample), ("MMORPG", sample[sample.IsMMORPG.eq(1)])):
        n = data.UserId.astype(str).isin(matched).sum()
        rows.append({"sample": label, "respondents": len(data), "at_least_one_sequential_match": n, "share": n / len(data)})
    out = ROOT / "output/2026/round3"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out / "VT1_sequential_match_support.csv", index=False)
    pd.DataFrame({"coded_recall_option": list(ACTION_LABEL_MAP), "log_action_tokens": ["; ".join(tokens) for tokens in ACTION_LABEL_MAP.values()]}).to_csv(
        out / "VT1_recall_action_mapping.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run()
from gmcmc2026.surveyProcess import compute_ac_from_pca_behavior
import numpy as np
panel=pd.read_csv(inputs/'VT1.csv',float_precision='round_trip')
cols=['AgenticBeh','CommunalBeh']
rows=[]
for file in ['rules.xlsx','field_rules.csv']:
    values=compute_ac_from_pca_behavior(panel.drop(columns=cols),rules_path=str(inputs/file))
    if file=='rules.xlsx':np.testing.assert_allclose(values[cols],panel[cols],atol=1e-10,rtol=0)
    for a,b in zip(cols,['Agentic','Communal']):
        rows.append([file,a,len(values),values[a].corr(panel[b]),values[a].corr(panel[a])])
pd.DataFrame(rows,columns=['rules','score','n','same_trait_r','episode_score_correlation']).to_csv(ROOT/'output/2026/round3/rule_comparison.csv',index=False)
