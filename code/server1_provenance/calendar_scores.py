"""Calendar-day scoring shared by the Server 1 export and replication checks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
KEY=['characterid','date']
PC=['PCA0_7d','PCA1_7d']
BI=['PCA0_Bi_7d','PCA1_Bi_7d']
ACTIONS=['AchievementMake','FriendMake','GuildJoin','Levelup','PVE']

def fit_projection(counts):
    """Fit once on all logged days. Orient the two signs by Levelup and FriendMake."""
    from sklearn.decomposition import PCA
    x=counts[ACTIONS].astype(float)
    avg=x.mean()
    sd=x.std(ddof=0)
    w=PCA(n_components=2,svd_solver='covariance_eigh').fit((x-avg)/sd).components_.T
    w*=np.sign([w[3,0],w[1,1]])
    return pd.DataFrame(w,index=ACTIONS,columns=['PC1','PC2']).assign(mean=avg,scale=sd)

def score(panel,counts,projection,through=None):
    """Use panel keys even when there is no rule on the outcome day."""
    if panel.duplicated(KEY).any() or panel[KEY].isna().any().any():raise ValueError('Panel keys')
    raw=counts.set_index(KEY)[projection.index]
    if not raw.index.is_unique or raw.isna().any().any():raise ValueError('Rule-day keys or counts')
    dates=pd.to_datetime(panel.date)
    total=np.zeros((len(panel),2))
    for lag in range(1,8):
        index=pd.MultiIndex.from_arrays([panel.characterid,(dates-pd.Timedelta(days=lag)).dt.strftime('%Y-%m-%d')])
        daily=raw.reindex(index,fill_value=0).to_numpy()
        total+=((daily-projection['mean'].values)/projection.scale.values)@projection[['PC1','PC2']].values
    avg=total/7
    ref=avg if through is None else avg[dates<=pd.Timestamp(through)]
    if not len(ref) or np.any(ref.std(0)==0):raise ValueError('Invalid reference period')
    cut=ref.mean(0)
    result=panel[KEY].copy()
    result[PC]=(avg-cut)/ref.std(0)
    result[BI]=(avg>cut).astype('int8')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Use the final sample keys with the full Server 1 daily rule counts.')
    ap.add_argument('panel');ap.add_argument('counts');ap.add_argument('output')
    ap.add_argument('--through',help='Last training date, e.g. 2011-01-27 for forecasting')
    ap.add_argument('--projection',help='Stored full-log basis, required for a subset of rule days')
    args=ap.parse_args()
    def read(p,cols):
        d=pd.read_csv(p,usecols=lambda c:c in cols+['day'],dtype={'characterid':str},float_precision='round_trip')
        if 'date' not in d:d=d.rename(columns={'day':'date'})
        d.date=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d')
        return d
    panel=read(args.panel,KEY);counts=read(args.counts,KEY+ACTIONS)
    basis=pd.read_csv(args.projection,index_col=0) if args.projection else fit_projection(counts)
    counts=counts[counts.characterid.isin(panel.characterid)]
    score(panel,counts,basis,args.through).to_csv(args.output,index=False,mode='x')
