"""Reconstruct the 2018 calendar, transactions and controls from restricted logs.

Usage: python tasks/build2018.py LOG_DIRECTORY INPUT_DIRECTORY NEW_DIRECTORY
The two inputs provide the eligible keys and the session-based features.
No raw log or account key is copied to the output.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from mode2018 import KEY, read_panel, rebuild

SOURCES = ('playerlogin', 'fatigue', 'friendflow', 'itemenhance', 'payflow',
           'shopflow', 'pkflow', 'playerexpflow', 'roundflow', 'tgoalawardflow',
           'tmarragevalueflow', 'guildflow')
EXTRA = {
    'fatigue': ['_iFatigue', '_AddOrReduce', 'id'],
    'shopflow': ['_iMoneyValue', '_iMoneyType', '_iShopType', 'id', '_iMoneyValueExt', '_iItemCount', '_iItemID'],
}

def construct(logs, inputs):
    panel = read_panel(inputs/'cohort2018.csv')
    transfer = read_panel(inputs/'transfer2018.csv')
    assert panel[KEY].equals(transfer[KEY]) and not panel.duplicated(KEY).any()
    roles = set(panel.characterid)
    origin = pd.Timestamp(panel.date.min())-pd.Timedelta(days=7)
    dates = pd.date_range(origin, panel.date.max()).strftime('%Y-%m-%d')
    grid = pd.MultiIndex.from_product([sorted(roles), dates], names=KEY)
    order = pd.MultiIndex.from_frame(panel[KEY])
    def project(series):
        return series.reindex(order, fill_value=0).to_numpy()
    def lag(series):
        # A zero for a missing date keeps the window in calendar days.
        day = series.reindex(grid, fill_value=0).astype(float)
        prior = day.groupby(level=0, sort=False).shift(1)
        totals = prior.groupby(level=0, sort=False).rolling(7, min_periods=7).sum().droplevel(0)
        z = project(totals)
        assert np.isfinite(z).all()
        return np.log1p(z)
    days = []
    for name in SOURCES:
        path = logs/('_log'+name+'.csv')
        fields = pd.read_csv(path, nrows=0).columns
        role = next(c for c in fields if c in ('_vRoleID','_RoleID','_RoleId'))
        account = next(c for c in fields if c in ('_vopenid','_OpenId'))
        parts = []
        for g in pd.read_csv(path, usecols=[role,account,'_dtEventTime']+EXTRA.get(name,[]),
                             dtype={role:str,account:str}, chunksize=250000, encoding_errors='replace'):
            g = g.rename(columns={role:'characterid',account:'account','_dtEventTime':'stamp'})
            g['date'] = g.stamp.str[:10]
            g = g[g.date.between(dates[0],dates[-1])].copy()
            if name == 'tmarragevalueflow':
                # This export stored rounded role IDs. Require a unique match within the account.
                g['account'] = g.account.str.removesuffix('.0')
                g['stored'] = g.pop('characterid').astype(float)
                g = g.merge(lookup, on=['account','stored'], how='left',validate='many_to_one')
                assert g.characterid.notna().all()
            else:
                g = g[g.characterid.isin(roles)].copy()
            if name == 'guildflow':
                g['account'] = g.account.str.removesuffix('.0')
            if name == 'fatigue':
                g = g[g._AddOrReduce==1]
            if name not in EXTRA and name!='playerlogin':
                g = g[['characterid','account','date']].drop_duplicates()
            parts.append(g)
        t = pd.concat(parts,ignore_index=True)
        pairs = t[['characterid','account']].drop_duplicates()
        if name == 'playerlogin':
            lookup = pairs.assign(stored=pairs.characterid.astype(float))
            assert len(lookup)==len(roles) and not lookup.duplicated(['account','stored']).any()
            login = t.drop_duplicates(['characterid','stamp']).groupby(KEY).size()
        assert len(pairs.merge(lookup, on=['characterid','account']))==len(pairs)
        # Payflow dates, like other activity dates, contribute to the play indicator.
        days.append(t[KEY].drop_duplicates())
        if name == 'fatigue':
            fatigue = t.drop_duplicates().groupby(KEY)._iFatigue.sum()
        if name == 'shopflow':
            assert t._iMoneyValue.gt(0).all() and not t.duplicated().any()
            shop = t.groupby(KEY)
            count = shop.size()
            value = shop._iMoneyValue.sum()
    played = pd.concat(days).drop_duplicates().groupby(KEY).size()
    login = pd.concat([played,login],axis=1).max(axis=1)
    panel['played'] = project(played).astype(int)
    panel['purchase_log1p'] = np.log1p(project(value))
    panel['shop_transactions'] = project(count).astype(int)
    panel['log_total_num_login_7d'] = lag(login)
    panel['log_total_num_fatigue_exhausted_7d'] = lag(fatigue)
    panel['log_total_num_purchases_7d'] = lag(count)
    panel = rebuild(panel.drop(columns=['stage_team_max'],errors='ignore'),logs)
    assert panel.shop_day_match.eq(1).all()
    assert ((panel.shop_transactions>0)<=panel.played).all()
    # Purchase history is stored only in the cohort panel.
    assert set(panel).intersection(transfer)==set(KEY)
    return panel,transfer

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['logs','inputs','destination']:
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    panel,transfer=construct(args.logs,args.inputs)
    args.destination.mkdir(parents=True,exist_ok=True)
    for key,frame in [('cohort2018',panel),('transfer2018',transfer)]:
        frame.to_csv(args.destination/(key+'.csv'),index=False,mode='x',lineterminator='\n')
    print(len(panel),panel.played.sum(),panel.shop_transactions.sum(),(panel.shop_transactions>0).sum())
