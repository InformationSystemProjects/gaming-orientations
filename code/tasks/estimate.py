from locations import inputs
"""Regenerate posterior tables from the corrected panel and player CSVs."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import sampling as sm
import mode2018
root=Path(__file__).resolve().parents[1];out=root/'output/2026'/'posterior';out.mkdir(exist_ok=True)
A=['PCA0_Bi_7d','PCA1_Bi_7d'];B=['PCA0_7d','PCA1_7d']
H=['log_total_num_login_7d','log_total_num_fatigue_exhausted_7d','log_total_num_purchases_7d']
def read(n):return pd.read_csv(inputs/(n+'.csv'),dtype={'characterid':str},float_precision='round_trip')
def design(n, panel=None):
 cohort=n.startswith('later')
 d=read('cohort2018' if cohort else 'panel') if panel is None else panel.copy()
 assert not d.duplicated(['characterid','date']).any()
 assert np.array_equal(d[A].values,d[B].values>d[B].mean().values)
 p=n.split('_')[-1];binary=p in ('play','convert')
 if n in mode2018.CASES:
  d=mode2018.select(d,n)
 elif p not in ('play','intensity'):d=d[d.played==1].copy()
 if p=='amount':d=d[d.conversion==1].copy()
 y=np.log(d.purchase_amount_raw) if p=='amount' else d[dict(play='played',convert='conversion',buy='purchase_log1p',intensity='log_EngageInt')[p]]
 names=A.copy()+([] if 'base_' in n else H)
 if n.startswith(('days','replace')):
  if n.startswith('replace'):names.remove(H[0])
  names+=['past_engagement_'+('7' if n.startswith('replace') else n[4])+'d']
 if 'nofatigue_' in n:names.remove(H[1])
 if 'event_' in n:
  d['Event']=(d.date>='2011-01-27').astype(int);names+=['Event']
 if 'level_' in n:names+=['progression_level_z','progression_level_z2']
 if 'network_' in n:names+=['network_group_exposure_7d']
 if 'mod_' in n:
  mode='PriorMultiplayerBi' if 'past_' in n else 'pve_group'
  d['AM']=d[A[0]]*d[mode];d['CM']=d[A[1]]*d[mode];names+=[mode,'AM','CM']
 if 'no_event' in d:
  d['A_unknown']=d[A[0]]*d.no_event;d['C_unknown']=d[A[1]]*d.no_event
  names+=['no_event','A_unknown','C_unknown']
 x=d[names].astype(float).copy()
 for c in names:
  if not x[c].isin([0,1]).all():x[c]=(x[c]-x[c].mean())/x[c].std(ddof=0)
 g,ids=pd.factorize(d.characterid)
 if not cohort:
  pl=read('players').set_index('characterid').loc[ids]
  for c in ['male','log_tenure']+(['log_friendmake_n'] if 'network_' in n else []):
   v=pl[c].fillna(pl[c].median());x[c]=((v-v.mean())/(v.std(ddof=0) if c!='male' else 1)).values[g]
 x.insert(0,'intercept',1.)
 assert np.isfinite(x).all().all() and np.isfinite(y).all()
 return np.ascontiguousarray(x.values),y.values.astype(float),g,list(x.columns),binary
def fit(n, panel=None):
 import arviz as az
 x,y,g,names,binary=design(n, panel)
 if binary:
  def chain(j):
   return sm.fit_chain(x,y,g,20261212+j,1000,3000,True,(14,22))
  with ThreadPoolExecutor(4) as chains:
   jobs=list(chains.map(chain, range(4)))
  b=np.stack([z[0] for z in jobs]);gap=max(list(z[1].values())[-1] for z in jobs)
  names+=['player_sd']
 else:
  b=np.stack([sm.fit_gaussian(x,y,g,20261212+j) for j in range(4)]);gap=0
  names+=['player_sd','error_sd']
 vals=dict(zip(names,b.transpose(2,0,1)))
 a,c=[vals[t] for t in A];vals['contrast']=a-c if n.endswith(('play','intensity')) else c-a
 if 'AM' in names:
  vals.update(interaction=vals['CM']-vals['AM'],multi_A=a+vals['AM'],multi_C=c+vals['CM'],multi_gap=c+vals['CM']-a-vals['AM'])
 if 'no_event' in names:
  vals['unobserved_C']=c+vals['C_unknown']
  vals['unobserved_gap']=c+vals['C_unknown']-a-vals['A_unknown']
  vals['multi_vs_unobserved']=vals['multi_gap']-vals['unobserved_gap']
 di=az.summary(vals,round_to='none')
 rows=[]
 for term,v in vals.items():rows.append([n,len(y),len(set(g)),term,v.mean(),*np.quantile(v,[.025,.975]),(v>0).mean(),di.loc[term,'r_hat'],di.loc[term,'ess_bulk'],gap,4,v.shape[1]])
 result=pd.DataFrame(rows,columns='model n players term estimate lo hi p_positive rhat ess grid_gap chains draws'.split())
 if panel is None and n in {'base_play','main_play','base_buy','main_buy','mod_buy','main_convert','main_amount'}:
  # Table 2 stars use empirical equal-tailed intervals, including for paired differences.
  for level in (90,99):
   q=(100-level)/200
   result[[f'lo{level}',f'hi{level}']]=np.array([np.quantile(v,[q,1-q]) for v in vals.values()])
  # Score a player jointly over all observed days, integrating out the player intercept.
  waic,flags,max_var=sm.player_waic(x,y,g,b.reshape(-1,b.shape[-1]),binary)
  result['waic']=waic
  result['waic_high_variance_players']=flags
  result['waic_max_variance']=max_var
 return result
def run(n):
 result=fit(n)
 result.to_csv(out/(n+'.csv'),index=False)
 print(n,result.rhat.max(),result.ess.min(),result.grid_gap.max(),flush=True)
MODELS = 'main_play main_buy mod_buy days7_play later_play main_convert main_amount mod_convert mod_amount days7_buy days7_mod_buy replace_play replace_buy later_buy past_mod_buy main_intensity base_buy base_play level_buy network_buy level_play network_play nofatigue_play nofatigue_buy event_play event_buy'.split()+list(mode2018.CASES)
if __name__=='__main__':
 tasks=sys.argv[1:] or MODELS
 with ProcessPoolExecutor(3) as pool:list(pool.map(run,tasks))
