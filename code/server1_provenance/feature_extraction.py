"""Prepare the 2011 sample, play indicator and two lagged controls."""
import numpy as np
import pandas as pd

KEY = ["characterid", "date"]
ACTIONS = ["PVE", "SkillChange", "FriendMake", "Trade", "PVP", "GuildJoin",
           "Levelup", "AchievementMake", "QuestComplete"]


def select_ids(population):
    ids = sorted(set(map(str, population)))
    if len(ids) != 172094:
        raise ValueError("Expected 172,094 distinct character keys from the sampling frame")
    return np.random.default_rng(124).permutation(ids)[:10000]


def play_day(daily):
    # Daily fatigue use is a flow. The remaining balance is a different field.
    if "daily_fatigue_used" in daily:
        spent = daily.daily_fatigue_used.gt(600)
    else:
        spent = daily.spent_gt600.eq(1)
    activity = daily[ACTIONS].gt(0).any(axis=1)
    return (daily.played_original.eq(1) | daily.login_observed.gt(0)
            | daily.Logout.gt(0) | activity | spent).astype("int8")


def previous_level(panel):
    ordered = panel.sort_values(KEY)
    window = ordered.groupby("characterid").daily_level.rolling(14, min_periods=1).max()
    level = window.groupby(level=0).shift().droplevel(0)
    level = level.fillna(level.median())
    return ((level - level.mean()) / level.std(ddof=0)).reindex(panel.index)


def group_exposure(daily):
    return np.log1p(daily.pve_party_size_sum_7d.fillna(0).clip(lower=0))
