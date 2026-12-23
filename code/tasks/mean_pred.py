from screen import *
from gmcmc2026.models import prepare_model_data
from dataclasses import replace
from scipy.special import expit
from gmcmc2026.round3_prediction import resampled_auc,weighted_errors
from sklearn.metrics import roc_auc_score
out=root/'output/2026'/'prediction';out.mkdir(exist_ok=True)
A=['PCA0_Bi_7d','PCA1_Bi_7d'];B=['PCA0_7d','PCA1_7d'];D=['DD_PC1','DD_PC2']
def recode(ds):
 d=ds.panel;d[A]=(d[B].values>0).astype(int)
 for c in A:
  if c+'Team' in d:d[c+'Team']=d[c]*d.pve_group
 return ds
def run():
 tr,te=[recode(data('2011_temporal_'+n)) for n in ['train','test']]
 print(tr.panel[B].mean(),tr.panel.date.max(),te.panel.date.min(),flush=True)
 rows=[]
 for task in ['engage','conversion','purchase','engagement_intensity']:
  sp=r.model_specifications(['temporal2011_'+task+'_theory_ac'])[0]
  scores={};preds={}
  for name,cols in [('DD',D),('binary',A),('continuous',B),('DD_binary',D+A),('DD_continuous',D+B),('counts',None)]:
   spec=replace(sp,predictors=tuple(cols)) if cols else r.model_specifications(['temporal2011_'+task+'_raw_behavior_counts'])[0]
   m=prepare_model_data(tr,spec,cfg);e=prepare_model_data(te,spec,cfg,transform=m.transform)
   if cols:assert list(m.predictor_names[:len(cols)])==cols
   b,_=fit(m);p=np.column_stack([np.ones(len(e.x)),e.x,e.x_player[e.group_index]])@b
   if not preds:
    y=e.outcome.astype(float);k=e.frame[['characterid','date']];ix,ids=pd.factorize(k.characterid,sort=True)
    w=np.random.default_rng(20261128).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype('int16')
   assert k.equals(e.frame[['characterid','date']]) and np.array_equal(e.outcome,y)
   preds[name]=expit(p) if sp.family=='bernoulli' else p
   print(task,name,flush=True)

  for metric in (['AUC','Brier'] if sp.family=='bernoulli' else ['RMSE']):
   for name,p in preds.items():
    if metric=='AUC':score=roc_auc_score(y,p);boot=resampled_auc(y,p,ix,w)
    else:
     power=.5 if metric=='RMSE' else 1.
     score=np.mean((p-y)**2)**power;boot=weighted_errors(y,p,ix,w)**power
    # Resample players with their test days together. Use the same draws for
    # every model so that score intervals and paired differences stay distinct.
    if not np.isfinite(boot).all():
     raise ValueError(f"Invalid bootstrap scores for {task}/{metric}/{name}")
    score_low,score_high=np.quantile(boot,[.025,.975])
    scores[name]=(score,boot)
    for ref in (['DD','binary' if name=='DD_binary' else 'continuous'] if name.startswith('DD_') else ['DD']):
     a,c=scores[ref];row=[task,metric,name,ref,len(y),score,score-a,*np.quantile(boot-c,[.025,.975]),score_low,score_high]
     rows.append(row);print(task,metric,name,ref,np.round(row[5:],6),flush=True)
 pd.DataFrame(rows,columns='task metric model reference n score delta low high score_low score_high'.split()).to_csv(out/'prediction.csv',index=False)
if __name__=='__main__':run()
