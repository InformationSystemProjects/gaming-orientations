"""Adjusted survey contrasts and normal-approximation power at two-sided alpha .05."""
from locations import inputs,repo
from gmcmc2026.round3_survey2 import ORDINAL,ORIENTATIONS,OUTCOMES
import numpy as np,pandas as pd
from scipy.stats import norm
o=repo/'output/2026/round3'
d=pd.read_csv(inputs/'VT2.csv')
d=d.loc[~d.InvalidFlag].copy()
for c,levels in ORDINAL.items():d[c]=d[c].map(dict(zip(levels,range(len(levels)))))
z=d[ORIENTATIONS]
d[[*ORIENTATIONS,*OUTCOMES]].corr().to_csv(o/'intention_correlations.csv')
rows=[]
for kind,a in [('binary',z.gt(z.median()).astype(float)),('continuous',(z-z.mean())/z.std(ddof=0))]:
 x=np.column_stack([np.ones(len(d)),a,d[list(ORDINAL)].astype(float)])
 L=np.linalg.solve(x.T@x,x.T)
 for name in OUTCOMES:
    y=d[name].to_numpy(float)
    beta=L@y
    v=np.eye(len(beta))[1]-np.eye(len(beta))[2]
    if name=='PurchaseIntention':v=-v
    diff=v@beta
    h=(L.T*x).sum(1)
    resid=y-x@beta
    se=np.linalg.norm((v@L)*resid/(1-h))
    classic=np.linalg.norm(v@L)*np.sqrt(resid@resid/(len(y)-x.shape[1]))
    rows.append([name,kind,diff,diff-1.96*se,diff+1.96*se,se,classic,(norm.ppf(.975)+norm.ppf(.8))*classic])
pd.DataFrame(rows,columns='outcome coding estimate lo hi HC3_SE model_SE MDE80'.split()).to_csv(o/'intention_ols.csv',index=False)
