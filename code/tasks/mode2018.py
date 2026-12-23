"""2018 daily team-play measures and the checks for Table A6.

Replication uses the two role-day maxima and the shop agreement flag in
cohort2018.csv. The optional --logs path rebuilds them from restricted logs.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

KEY = ['characterid', 'date']
FIELDS = ['round_team_max', 'stage_team_max', 'shop_day_match']
# model: (daily maximum, check all shop dates for this character, reference group)
CASES = {
    'later_mod_buy': ('round_team_max', False, 'all'),
    'later_matched_mod_buy': ('round_team_max', True, 'all'),
    'later_split_mod_buy': ('round_team_max', True, 'separate'),
    'later_observed_mod_buy': ('round_team_max', True, 'observed'),
    'later_stage_mod_buy': ('stage_team_max', True, 'all'),
    'later_stage_split_mod_buy': ('stage_team_max', True, 'separate'),
    'later_stage_observed_mod_buy': ('stage_team_max', True, 'observed'),
}

def read_panel(path):
    return pd.read_csv(path, dtype={'characterid': str}, float_precision='round_trip')

def by_day(logs, filename, values):
    frame = pd.read_csv(logs / filename, dtype={'_vRoleID': str},
                        usecols=['_vRoleID', '_dtEventTime', *values], low_memory=False)
    frame['date'] = pd.to_datetime(frame.pop('_dtEventTime'), errors='raise').dt.strftime('%Y-%m-%d')
    return frame.rename(columns={'_vRoleID': 'characterid'})

def rebuild(panel, logs):
    """Preserve role IDs as strings. A date is the calendar date in the log."""
    stages = ['_BattleType', '_BattleID']
    rounds = by_day(logs, '_logroundflow.csv', stages + ['_TeamMemberCount', '_Team'])
    assert rounds['_TeamMemberCount'].notna().all()
    assert rounds['_TeamMemberCount'].ge(2).eq(rounds['_Team']).all()
    unlock = pd.read_csv(logs / '_logroundunlockflow.csv', usecols=stages)
    # Match stage identifiers globally, without conditioning on a player's own progress.
    index = pd.MultiIndex.from_frame(unlock[stages].drop_duplicates())
    valid = (rounds['_BattleID'] > 0) & pd.MultiIndex.from_frame(rounds[stages]).isin(index)
    shops = by_day(logs, '_logshopflow.csv', ['_iMoneyValue'])
    totals = shops.groupby(KEY)['_iMoneyValue'].sum()
    data = panel.drop(columns=FIELDS, errors='ignore').copy()
    for name, frame in [('round_team_max', rounds), ('stage_team_max', rounds[valid])]:
        maxima = frame.groupby(KEY)['_TeamMemberCount'].max().rename(name)
        data = data.merge(maxima, on=KEY, how='left', validate='one_to_one')
        # The moderator applies only to play days. Missing means no applicable event.
        data[name] = data[name].where(data.played.eq(1)).astype('Int16')
    raw = totals.reindex(pd.MultiIndex.from_frame(data[KEY]), fill_value=0)
    data['shop_day_match'] = np.isclose(np.log1p(raw.to_numpy()), data.purchase_log1p,
                                        rtol=1e-5, atol=1e-6).astype(int)
    data['pve_group'] = data.round_team_max.ge(2).fillna(False).astype(int)
    assert data[KEY].equals(panel[KEY])
    validate(data)
    return data

def validate(d):
    assert not d.duplicated(KEY).any() and d[KEY].notna().all().all()
    assert d.played.isin([0, 1]).all() and d.shop_day_match.isin([0, 1]).all()
    assert d.pve_group.eq(d.round_team_max.ge(2).fillna(False)).all()
    assert d.pve_group.le(d.played).all()
    for name in FIELDS[:2]:
        v = d[name].dropna()
        assert v.ge(0).all() and v.eq(v.round()).all()
        assert d.loc[d.played.eq(0), name].isna().all()
    assert d.stage_team_max.fillna(-1).le(d.round_team_max.fillna(-1)).all()

def select(d, model):
    field, matched, reference = CASES[model]
    validate(d)
    eligible = d.played.eq(1)
    if matched:
        # Check every date, including days outside the spending regression.
        eligible &= d.groupby('characterid').shop_day_match.transform('min').eq(1)
    if reference == 'observed':
        eligible &= d[field].notna()
    sample = d.loc[eligible].copy()
    sample['pve_group'] = sample[field].ge(2).fillna(False).astype(int)
    if reference == 'separate':
        sample['no_event'] = sample[field].isna().astype(int)
    return sample

def coverage(d):
    rows = []
    for model, (field, matched, reference) in CASES.items():
        x = select(d, model)
        team = int(x.pve_group.sum())
        no_event = int(x[field].isna().sum())
        rows.append([model, field, matched, reference, len(x), x.characterid.nunique(),
                     team, len(x)-team-no_event, no_event])
    return pd.DataFrame(rows, columns=['model', 'source', 'shop_matched', 'reference',
                        'days', 'players', 'team_days', 'observed_other_days', 'no_event_days'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.logs is not None:
        if args.panel is None or args.save is None:
            parser.error('--logs requires --panel and a new --save path')
        d = rebuild(read_panel(args.panel), args.logs)
        d.to_csv(args.save, index=False, mode='x', lineterminator='\n')
    else:
        if args.panel or args.save:
            parser.error('Supply --logs for extraction')
        from locations import inputs, repo
        d = read_panel(inputs/'cohort2018.csv')
        dest = repo/'output/2026'
        dest.mkdir(exist_ok=True, parents=True)
        coverage(d).to_csv(dest/'mode2018.csv', index=False)

if __name__ == '__main__':
    main()
