"""Build the nine prior-week rule totals used to fit the data-driven benchmark."""
import pandas as pd


def forecast_rules(daily, target):
    keys = pd.read_csv(target / "forecast.csv", dtype={"characterid": str},
                       usecols=["characterid", "date"])[["characterid", "date"]]
    idx = pd.MultiIndex.from_frame(keys)
    calendar = pd.date_range("2011-01-17", "2011-01-31").strftime("%Y-%m-%d")
    grid = pd.MultiIndex.from_product([sorted(keys.characterid.unique()), calendar],
                                      names=idx.names)
    if not idx.is_unique or not grid.equals(idx.sort_values()):
        raise ValueError("Expected one forecast row per player and calendar day")
    actions = ["AchievementMake", "FriendMake", "GuildJoin", "Levelup", "PVE",
               "PVP", "QuestComplete", "SkillChange", "Trade"]
    # Only observations in the benchmark panel contribute. Exclude the outcome day.
    days = daily[actions].reindex(grid, fill_value=0.)
    prior = days.groupby(level=0).shift(1, fill_value=0.)
    totals = prior.groupby(level=0).rolling(7, min_periods=1).sum().droplevel(0)
    totals.columns = ["rule__" + a + "_lag7" for a in actions]
    totals.reindex(idx).astype("float32").to_csv(target / "forecast_rules.csv")
