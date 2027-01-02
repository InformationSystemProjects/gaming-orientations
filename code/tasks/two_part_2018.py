"""Two-part purchase models for 2018 (Table A6a) and comparisons within player and week.

The logit and Gaussian models use the likelihoods, controls and priors of the 2011 two-part model. Each has
four chains of 1,000 warm-up iterations and 3,000 retained draws. Days without a round record stay in the
comparison group, form a separate category, or are excluded, as in Table A6. The last part repeats the Table
A18b model for 2018. No individual records or posterior samples are saved.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import arviz as az
from threadpoolctl import threadpool_limits
import estimate as est
import mode2018
import sampling as sm

A,H=est.A,est.H
dest=est.root/'output/2026/checks'
panel=est.read('cohort2018')
CORES={'all':'later_mod_','separate':'later_split_mod_','observed':'later_observed_mod_'}

def model_inputs(treatment,moderated,part):
    """Use daily shop value for both parts of the purchase model."""
    raw=np.expm1(panel.purchase_log1p)
    work=panel.assign(conversion=raw.gt(0).astype(int),purchase_amount_raw=raw)
    core=CORES[treatment] if moderated else 'later_'
    if core+'buy' in mode2018.CASES:
        mode2018.CASES[core+part]=mode2018.CASES[core+'buy']
    return est.design(core+part, panel=work)

def fit(job):
    (x,y,g,_,logit),j=job
    args=(x,y,g,20261212+j,1000,3000)
    return sm.fit_chain(*args,True,(14,22))[0] if logit else sm.fit_gaussian(*args)

def two_part():
    cases=[('all',m,p) for m in (False,True) for p in ('convert','amount')]
    cases+=[(t,True,p) for t in ('separate','observed') for p in ('convert','amount')]
    inputs=[model_inputs(*c) for c in cases]
    sizes=[len(i[1]) for i in inputs]
    assert sizes==[13772,7555,13772,7555,13772,7555,9471,6564],sizes
    with threadpool_limits(limits=1),ThreadPoolExecutor(min(os.cpu_count() or 1,14)) as pool:
        chains=list(pool.map(fit,[(i,j) for i in inputs for j in range(4)]))
    rows=[]
    for k,(case,(x,y,g,names,logit)) in enumerate(zip(cases,inputs)):
        b=np.stack(chains[4*k:4*k+4])
        vals=dict(zip(names+(['player_sd'] if logit else ['player_sd','error_sd']),b.transpose(2,0,1)))
        vals['C_minus_A']=vals[A[1]]-vals[A[0]]
        if 'AM' in vals:vals['CM_minus_AM']=vals['CM']-vals['AM']
        d=az.summary(vals,kind='diagnostics',round_to='none')
        for term,v in vals.items():
            rows.append(['shop',case[0],'H3' if case[1] else 'H2',case[2],len(y),g.max()+1,term,v.mean(),
                         *np.quantile(v,[.025,.975]),d.loc[term,'r_hat'],d.loc[term,'ess_bulk'],4,1000,3000])
    res=pd.DataFrame(rows,columns='source treatment model part n players term estimate lo hi rhat ess chains warmup draws'.split())
    assert res.rhat.max()<1.01 and res.ess.min()>400
    res.to_csv(dest/'two_part_2018.csv',index=False)

def within_week():
    rows=[]
    data=panel.assign(conversion=panel.purchase_log1p.gt(0).astype(int))
    for treatment,core in CORES.items():
        z=mode2018.select(data,core+'buy')
        z['week']=pd.to_datetime(z.date).dt.isocalendar().week
        z=z[z.groupby(['characterid','week']).pve_group.transform('nunique')==2].copy()
        z['AM']=z[A[0]]*z.pve_group;z['CM']=z[A[1]]*z.pve_group
        names=A+['pve_group','AM','CM']+H
        if 'no_event' in z:
            z['A_unknown']=z[A[0]]*z.no_event;z['C_unknown']=z[A[1]]*z.no_event
            names+=['no_event','A_unknown','C_unknown']
        ys=['conversion','purchase_log1p']
        v=z[names+ys].astype(float);v=v-v.groupby([z.characterid,z.week]).transform('mean')
        x=v[names].values;g=pd.factorize(z.characterid)[0];h=np.linalg.pinv(x.T@x)
        for outcome in ys:
            b=h@x.T@v[outcome].values
            score=np.zeros((g.max()+1,len(b)));np.add.at(score,g,x*(v[outcome].values-x@b)[:,None])
            cov=h@score.T@score@h
            for term,w in [('AM',{'AM':1}),('CM',{'CM':1}),('CM_minus_AM',{'CM':1,'AM':-1})]:
                c=np.array([w.get(k,0) for k in names]);e=c@b;se=np.sqrt(c@cov@c)
                rows.append([treatment,outcome,len(z),g.max()+1,term,e,e-1.96*se,e+1.96*se])
    pd.DataFrame(rows,columns='treatment outcome n players term estimate lo hi'.split()).to_csv(dest/'within_week_2018.csv',index=False)

if __name__=='__main__':
    two_part()
    within_week()
