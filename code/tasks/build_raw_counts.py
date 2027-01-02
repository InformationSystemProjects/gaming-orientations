"""Build raw_counts.csv: seven-day counts of the nine major actions in 2011 and 2018.

Each row is one player-day in forecast.csv (2011) or cohort2018.csv (2018). Each count covers the
seven calendar days before that day. Histories start on January 17 in 2011 and seven days before the
first outcome day in 2018, using only days preceding each outcome.

2011 uses the filled daily panel. 2018 uses the daily activity file for FriendMake, GuildJoin,
SkillChange, Trade, Levelup and AchievementMake, and the event sequence for PVE, PVP and
QuestComplete, which keeps the battle labels of the main 2018 analysis. The battle counts in the 2018
daily activity file are not used because the opponent log is stored as 70 identical daily files there.

Usage (GAMING_DATA set as in the README):
  python tasks/build_raw_counts.py <daily_202612fill.parquet> <raw_daily_features.csv.gz> <sequence.csv.gz> <output raw_counts.csv>
"""
import sys

import numpy as np
import pandas as pd

from loader import read

KEYS = ['characterid', 'date']
NINE = ['FriendMake', 'GuildJoin', 'PVE', 'PVP', 'SkillChange', 'Trade', 'AchievementMake', 'Levelup', 'QuestComplete']
BATTLES = ['PVE', 'PVP']


def prior_week(daily, keys, start):
    ids, days = pd.Index(keys.characterid.unique()), pd.date_range(start, keys.date.max())
    i, j = ids.get_indexer(keys.characterid), days.get_indexer(keys.date)
    assert (i >= 0).all() and (j >= 0).all()
    result = keys.copy()
    for action in NINE:
        grid = daily[action].unstack('date').reindex(index=ids, columns=days).fillna(0).to_numpy(float)
        total = np.c_[np.zeros(len(ids)), grid.cumsum(1)]
        result[action] = total[i, j] - total[i, np.maximum(j - 7, 0)]
    return result


def validate_counts(counts, keys):
    if list(counts.columns) != KEYS + NINE:
        raise ValueError('Expected player, date and nine action columns in the documented order')
    if counts[KEYS].isna().any().any() or counts.duplicated(KEYS).any():
        raise ValueError('Invalid player-day keys')
    values = counts[NINE].to_numpy(float)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
        raise ValueError('Weekly counts must be nonnegative integers')
    expected = keys[KEYS].astype({'characterid': str})
    actual = counts[KEYS].astype({'characterid': str})
    if len(actual) != len(expected) or len(actual.merge(expected, on=KEYS, validate='1:1')) != len(expected):
        raise ValueError('Action counts and prediction samples have different player-days')
    for year in [2011, 2018]:
        if not (counts.loc[counts.date.dt.year.eq(year), NINE].sum() > 0).all():
            raise ValueError(f'Missing action in {year}')
    if counts.loc[counts.date.eq('2011-01-17'), NINE].to_numpy().any():
        raise ValueError('The first 2011 forecast day has no prior action history')


def main(panel, features, sequence, target):
    f = read('forecast')
    d = pd.read_parquet(panel, columns=KEYS + NINE)
    d['characterid'], d['date'] = d.characterid.astype(str), pd.to_datetime(d.date)
    d = d[d.characterid.isin(set(f.characterid))].set_index(KEYS, verify_integrity=True)
    first = prior_week(d, f[KEYS].astype({'characterid': str}), '2011-01-17')

    c = read('cohort2018').astype({'characterid': str})
    who = set(c.characterid)
    a = pd.read_csv(features, dtype={'characterid': str}, parse_dates=['date']).rename(columns={'Achieve': 'AchievementMake'})
    a = a[a.characterid.isin(who)].set_index(KEYS, verify_integrity=True)
    q = pd.read_csv(sequence, dtype={'characterid': str}, usecols=['characterid', 'starttime', 'actiontype'])
    q = q[q.characterid.isin(who)].drop_duplicates()
    q['date'] = pd.to_datetime(q.starttime.str[:10])
    events = [*BATTLES, 'QuestComplete']
    q = q[q.actiontype.isin(events)].groupby(KEYS + ['actiontype']).size().unstack(fill_value=0)
    d = pd.concat([a[[x for x in NINE if x not in events]], q[events]], axis=1).fillna(0)[NINE]
    later = prior_week(d, c[KEYS], c.date.min() - pd.Timedelta(days=7))

    result = pd.concat([first, later], ignore_index=True)
    validate_counts(result, pd.concat([f[KEYS], c[KEYS]], ignore_index=True))
    result[NINE] = result[NINE].astype(int)
    result.to_csv(target, index=False)
    print('Saved', len(first), 'player-days in 2011 and', len(later), 'in 2018')


if __name__ == '__main__':
    main(*sys.argv[1:])
