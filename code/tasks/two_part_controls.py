"""Two-part purchase contrasts for Table A16a. Same likelihoods, design and priors
as the joint models. Four chains, each with 1000 warm-up and 3000 retained draws.
No individual records or posterior samples are saved.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import arviz as az
from threadpoolctl import threadpool_limits
from estimate import design, read, A, out
import sampling as sm

def model_inputs(case,margin):
    x,y,g,names,logit=design(('main' if case=='tenure' else case)+'_'+margin)
    assert names[1:3]==A
    if case=='tenure':
        panel=read('panel')
        df=panel[panel.played.eq(1)]
        if not logit:df=df[df.conversion.eq(1)]
        assert np.array_equal(pd.factorize(df.characterid)[0],g)
        assert np.array_equal(x[:,1:3],df[A].to_numpy())
        tenure=read('players').set_index('characterid').tenure
        assert tenure.median()==21
        hi=df.characterid.map(tenure.ge(21)).astype(float).to_numpy()
        assert np.isfinite(hi).all()
        x=np.ascontiguousarray(np.column_stack([x,hi,x[:,1]*hi,x[:,2]*hi]))
        names+=['long','A_long','C_long']
        low=(hi==0)
        assert ((low)&(x[:,1]==0)&(x[:,2]==1)).sum()==(166 if logit else 0)
        if not logit:assert (low.sum(),len(set(g[low])))==(108,74)
    assert (len(y),g.max()+1)==((59196,8796) if logit else (1059,556))
    return x,y,g,names,logit

def fit(inp,j):
    x,y,g,names,logit=inp
    args=(x,y,g,20261212+j,1000,3000)
    return sm.fit_chain(*args, True,(14,22))[0] if logit else sm.fit_gaussian(*args)

def summarize(key,inp,d):
    x,y,g,names,logit=inp
    terms=names+(['player_sd'] if logit else ['player_sd','error_sd'])
    vals=dict(zip(terms,d.transpose(2,0,1)))
    contrast=vals[A[1]]-vals[A[0]]
    target={'contrast':contrast}
    if key[0]=='tenure':
        target={'high':contrast+vals['C_long']-vals['A_long'],'low':contrast}
    stats=az.summary({**vals,**target},kind='diagnostics',round_to='none')
    for tag,v in target.items():
        yield [*key,tag,len(y),int(g.max()+1),v.mean(),*np.quantile(v,[.025,.975]),stats.r_hat.max(),stats.ess_bulk.min(),4,1000,3000]

if __name__=='__main__':
    dest=out.parent/'checks'
    dest.mkdir(exist_ok=True)
    res=[]
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=min(12,os.cpu_count() or 1)) as pool:
        pending={}
        for part in ['amount','convert']:
            for spec in ['main','level','network','event','tenure']:
                key=spec,part
                inp=model_inputs(*key)
                pending[key]=inp,[pool.submit(fit,inp,j) for j in range(4)]
        for k,(inp,jobs) in pending.items():
            d=np.stack([j.result() for j in jobs])
            print(k,flush=True)
            res.extend(summarize(k,inp,d))
    z=pd.DataFrame(res,columns='specification part contrast n players estimate lo hi max_rhat min_ess chains warmup draws'.split())
    assert len(z)==12 and np.isfinite(z.iloc[:,3:].values).all()
    z.to_csv(dest/'two_part_controls.csv',index=False)
    print(z[['specification','part','contrast','estimate','lo','hi','max_rhat','min_ess']].round(4).to_string(index=False))
