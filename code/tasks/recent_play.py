"""Additional joint models controlling for the preceding week's play days (Table A14, Panels A-C)."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import arviz as az
from threadpoolctl import threadpool_limits
from estimate import design, read, A, out
import sampling

def fit(model,active):
    x,y,g,terms,binary=design(model)
    if active:
        d=read('panel')
        if not model.endswith('_play'): d=d[d.played==1]
        if model.endswith('_amount'): d=d[d.conversion==1]
        assert np.array_equal(pd.factorize(d.characterid)[0],g)
        keep=d.past_engagement_7d.gt(0).values
        x,y,g=np.ascontiguousarray(x[keep]),y[keep],pd.factorize(g[keep])[0]
    terms=terms+(['player_sd'] if binary else ['player_sd','error_sd'])
    def chain(j):
        if binary:
            return sampling.fit_chain(x,y,g,20261212+j,1000,3000,True,(14,22))[0]
        return sampling.fit_gaussian(x,y,g,20261212+j,1000,3000)
    with ThreadPoolExecutor(max_workers=4) as pool:
        draws=np.stack(list(pool.map(chain,range(4))))
    vals=dict(zip(terms,draws.transpose(2,0,1)))
    a,c=[vals[t] for t in A]
    vals['contrast']=a-c if model.endswith('_play') else c-a
    if 'AM' in terms:
        vals.update(interaction=vals['CM']-vals['AM'],multi_A=a+vals['AM'],
                    multi_C=c+vals['CM'],multi_gap=c+vals['CM']-a-vals['AM'])
    stats=az.summary(vals,kind='diagnostics',round_to='none')
    rows=[]
    for term,v in vals.items():
        rows.append(['B' if active else 'A',model,len(y),int(g.max()+1),term,v.mean(),*np.quantile(v,[.025,.975,.05,.95,.005,.995]),
                     stats.loc[term,'r_hat'],stats.loc[term,'ess_bulk'],4,1000,3000])
    print(model,active,len(y),int(g.max()+1),np.round([vals['contrast'].mean(),*np.quantile(vals['contrast'],[.025,.975]),vals['past_engagement_7d'].mean()],5),stats.r_hat.max(),stats.ess_bulk.min(),flush=True)
    return rows

if __name__=='__main__':
    dest=out.parent/'checks'
    dest.mkdir(exist_ok=True)
    rows=[]
    with threadpool_limits(1):
        for model in ('days7_buy','days7_mod_buy','days7_amount','days7_convert','days7_play'):
            for active in [False,True]:
                rows.extend(fit(model,active))
    pd.DataFrame(rows,columns='panel model n players term estimate lo hi lo90 hi90 lo99 hi99 rhat ess chains warmup draws'.split()).to_csv(dest/'recent_play.csv',index=False)
