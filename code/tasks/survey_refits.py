"""Full-sample adjusted intention contrasts (A22) and latent refit (A26a)."""
from locations import inputs as data, repo
from vt2_latent import setup, sample, report
from concurrent.futures import ProcessPoolExecutor
out = repo / "output/2026/checks"
import pandas as pd,numpy as np
from gmcmc2026.round3_survey2 import posterior_draws,ORDINAL,OUTCOMES,ORIENTATIONS
import arviz as az

def all_respondents():
    d=pd.read_csv(data/'VT2.csv')
    for c,levels in ORDINAL.items():d[c]=d[c].map(dict(zip(levels,range(len(levels)))))
    rows=[]
    assert len(d)==417
    for sample,t in [('all',d)]:
     for coding in ['continuous']:
      z=t[ORIENTATIONS]
      z=(z-z.mean())/z.std(ddof=0)
      x=np.column_stack([np.ones(len(t)),z,t[list(ORDINAL)].astype(float)])
      assert np.isfinite(x).all()
      for j,name in enumerate(OUTCOMES):
       b,sig,_=posterior_draws(x,t[name].to_numpy(float),20261134+j)
       diff=(b[:,:,1]-b[:,:,2])*(1-2*j)
       diag=az.summary({'b':b,'sigma':sig,'diff':diff},kind='diagnostics',round_to='none')
       rows.append([sample,len(t),coding,name,diff.mean(),*np.quantile(diff,[.025,.975]),diag.r_hat.max(),diag.ess_bulk.min()])
    res=pd.DataFrame(rows,columns='sample n coding outcome contrast lo hi maxRhat minESS'.split())
    res.to_csv(out/'full_survey.csv', index=False)

if __name__=='__main__':
 out.mkdir(exist_ok=True)
 all_respondents()
 name='theory_wide'
 fit=setup(name)
 with ProcessPoolExecutor(4) as pool: log,x=zip(*pool.map(sample,[(fit,12111+s,1000,3000) for s in range(4)]))
 x=np.stack(x)
 rows,diagn=report(name,x)
 assert x.shape[:2]==(4,3000)
 print(diagn,log)
 assert all(entry[-1]==0 for entry in log)
 pd.DataFrame([diagn],columns='case chains retained maxRhat minBulk minTail'.split()).assign(warmup=1000).to_csv(out/'latent_refit.csv',index=False)
