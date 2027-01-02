"""Matched comparison of the purchase specifications on the 2011 Table A7 holdout.
The prediction group runs this check after fitting the A7 forecasting models.
Only aggregate scores, paired intervals and chain diagnostics are saved.
"""
import os
import hashlib
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('NUMBA_NUM_THREADS','6')
from concurrent.futures import ThreadPoolExecutor
code=Path(__file__).resolve().parents[1]
out=code/'output'/'2026'/'prediction'/'purchase_models'
out.mkdir(exist_ok=True,parents=True)
import numpy as np
import pandas as pd
from scipy.special import expit
from dataclasses import replace
from numba import njit,prange
from loader import data,cfg,r,inputs
from gmcmc2026.models import prepare_model_data
from gmcmc2026.round3_prediction import weighted_errors
import sampling as sm
# Use the exact prepared panels for the chronological forecast.
manifest=pd.read_csv(code/'maps'/'DATA_SHA256.csv').set_index('name')
for name in ('forecast.csv','forecast_players.csv'):
    digest=hashlib.sha256((inputs/name).read_bytes()).hexdigest()
    if digest!=manifest.at[name,'sha256']:
        raise ValueError('Input version mismatch: '+name)

A=['PCA0_Bi_7d','PCA1_Bi_7d']
B=['PCA0_7d','PCA1_7d']
train,test=[data('2011_temporal_'+i) for i in ('train','test')]
for bundle in [train,test]:
    d=bundle.panel
    d[A]=(d[B].values>0).astype(int) # Table A7 training-centered scores.
    assert (d.conversion==(d.purchase_log1p>0)).all()
    assert (d.purchase_log1p>=0).all() and not d.duplicated(['characterid','date']).any()
assert train.panel.date.min()==pd.Timestamp('2011-01-17')
assert train.panel.date.max()==pd.Timestamp('2011-01-27')
assert test.panel.date.min()==pd.Timestamp('2011-01-28')
assert test.panel.date.max()==pd.Timestamp('2011-01-31')
def design(m):
    return np.ascontiguousarray(np.column_stack([np.ones(len(m.x)),m.x,m.x_player[m.group_index]]))
def prepare(task):
    sp=r.model_specifications(['temporal2011_'+task+'_theory_ac'])[0]
    m=prepare_model_data(train,sp,cfg)
    h=prepare_model_data(test,sp,cfg,transform=m.transform)
    assert list(m.predictor_names[:2])==A
    return m,h
one,h1=prepare('purchase')
conv,h2=prepare('conversion')
assert np.array_equal(design(h1),design(h2)) and np.array_equal(design(one),design(conv))
assert np.array_equal(h2.outcome,h1.outcome>0)
assert h1.frame[['characterid','date']].equals(h2.frame[['characterid','date']])
# Conditional amount equation: log(RMB) among buyers. Normalize using training buyers.
pos=replace(one.spec,sample_filter='played == 1 and conversion == 1')
amt=prepare_model_data(train,pos,cfg)
assert np.array_equal(amt.outcome,one.outcome[one.outcome>0])
amt=replace(amt,outcome=np.log(np.expm1(amt.outcome)))
ha=prepare_model_data(test,one.spec,cfg,transform=amt.transform)
assert ha.frame[['characterid','date']].equals(h1.frame[['characterid','date']])
X=design(h1)
XA=design(ha)
y=h1.outcome
ix,ids=pd.factorize(h1.frame.characterid,sort=True)
assert len(y)==24104 and len(ids)==8678
weights=np.random.default_rng(20261128).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype('int16')
print('Train, training purchases, test, test players:',len(one.outcome),len(amt.outcome),len(y),len(ids))
def report(name,direct,hurdle):
    vals=[]
    for pred in [direct,hurdle]:
        assert pred.shape==y.shape and np.isfinite(pred).all()
        score=np.mean((pred-y)**2)**.5
        boot=weighted_errors(y,pred,ix,weights)**.5
        vals.append((score,boot))
    vals.append((vals[0][0]-vals[1][0],vals[0][1]-vals[1][1]))
    rows=[[name,lab,len(y),len(ids),score,*np.quantile(boot,[.025,.975])] for lab,(score,boot) in zip(['one_part','two_part','one_minus_two'],vals)]
    tab=pd.DataFrame(rows,columns=['estimation','comparison','play_days','players','RMSE_or_difference','lo95','hi95'])
    tab.to_csv(out/(name+'_rmse.csv'),index=False)
    print(tab.to_string(index=False))
# The amount model is Gaussian in log(RMB). Integrate the log(1+RMB)
# transformation before multiplying by the predicted purchase likelihood.
# As in A7, random intercept deviations are set to zero at prediction.
nodes,gh=np.polynomial.hermite_e.hermegauss(20)
gh=gh/np.sqrt(2*np.pi)
@njit(parallel=True)
def conditional_score(xa,draws,grid,w):
    result=np.empty(xa.shape[0])
    for i in prange(xa.shape[0]):
        total=0.
        for j in range(draws.shape[0]):
            eta=0.
            for k in range(xa.shape[1]):
                eta+=xa[i,k]*draws[j,k]
            for l in range(len(grid)):
                z=eta+draws[j,-1]*grid[l]
                total+=w[l]*(max(z,0.)+np.log1p(np.exp(-abs(z))))
        result[i]=total/draws.shape[0]
    return result
def bayesian():
    import arviz as az
    checks=[]
    def fit4(m,tag):
        x=design(m)
        g=m.group_index.astype(int)
        t=m.outcome.astype(float)
        def chain(j):
            if tag=='incidence':
                return sm.fit_chain(x,t,g,20261212+j,1000,3000,True,(14,22))[0]
            return sm.fit_gaussian(x,t,g,20261212+j)
        if tag=='incidence':
            with ThreadPoolExecutor(max_workers=4) as pool:
                b=np.stack(list(pool.map(chain,range(4))))
        else:
            b=np.stack([chain(j) for j in range(4)])
        diag=az.summary({'params':b},kind='diagnostics',round_to='none')
        checks.append([tag,len(t),b.shape[0],b.shape[1],diag.r_hat.max(),diag.ess_bulk.min()])
        print('Model, obs, chains, samples/chain, max Rhat, min ESS:',checks[-1])
        return b.reshape(-1,b.shape[-1])
    bc=fit4(conv,'incidence')
    by=fit4(one,'direct')
    ba=fit4(amt,'amount')
    pd.DataFrame(checks,columns=['model','n','chains','draws','max_rhat','min_ess']).to_csv(out/'diagnostics.csv',index=False)
    direct=X@by[:,:X.shape[1]].mean(axis=0)
    p=np.mean([expit(X@b[:,:X.shape[1]].T).mean(axis=1) for b in np.array_split(bc,32)],axis=0)
    # Two equations have independent priors and are estimated separately.
    # Integrate over the posterior in both equations using all draws.
    u,index=np.unique(XA,axis=0,return_inverse=True)
    cond=conditional_score(u,ba,nodes,gh)[index.ravel()]
    report('bayesian',direct,p*cond)
if __name__=='__main__':
    bayesian()
