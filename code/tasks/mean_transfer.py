from mean_pred import *
from gmcmc2026.binary_measurement2018 import frozen_cutoffs,binary_columns,binary_support
from gmcmc2026.round3_conversion_transfer import conversion_comparison

tr=recode(data('2011_frozen_benchmark_train'));te=data('2018_frozen_benchmark')
f=tr.panel;t=te.panel
fq=read('transfer_basis')
assert np.array_equal(fq.characterid.values,f.characterid.values) and np.array_equal(fq.date.values,f.date.values)
cuts,audit=frozen_cutoffs(fq[B],f[A]);t[A]=binary_columns(t,cuts)
print('training',f[B].mean(),cuts,audit,'2018 support',binary_support(t,t.characterid),flush=True)
for name,frame in zip(['conversion','paired_conversion'],conversion_comparison(f,t)):frame.to_csv(out/('transfer_'+name+'.csv'),index=False)
f[B]=fq[B].values
rows=[]
for task in ['engage','purchase']:
 sp=r.model_specifications(['transfer2018_'+task+'_theory_ac'])[0];print(sp.controls,sp.player_controls,flush=True)
 for label,cols in [('DD',D),('binary',A)]:
  spec=replace(sp,predictors=tuple(cols))
  m=prepare_model_data(tr,spec,cfg);e=prepare_model_data(te,spec,cfg,transform=m.transform)
  b,_=fit(m);pred=np.column_stack([np.ones(len(e.x)),e.x,e.x_player[e.group_index]])@b
  if task=='engage':pred=expit(pred)
  y=e.outcome.astype(float);ix,ids=pd.factorize(e.frame.characterid,sort=True)
  w=np.random.default_rng(20261128).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype('int16')
  if task=='engage':
   score=roc_auc_score(y,pred);boot=resampled_auc(y,pred,ix,w)
  else:score=np.mean((y-pred)**2)**.5;boot=weighted_errors(y,pred,ix,w)**.5
  # Marginal intervals use each model's draws, paired intervals their differences.
  mse_boot=weighted_errors(y,pred,ix,w)
  if not np.isfinite(boot).all() or not np.isfinite(mse_boot).all():
   raise ValueError('Invalid transfer bootstrap scores')
  mse=np.mean((y-pred)**2)
  if label=='DD':
   ref=score;br=boot
   ref_mse=mse;ref_mse_boot=mse_boot
   ref_keys=e.frame[['characterid','date']].reset_index(drop=True)
   ref_y=y.copy()
  else:
   assert e.frame[['characterid','date']].reset_index(drop=True).equals(ref_keys)
   assert np.array_equal(y,ref_y)
  row=[task,label,len(y),score,score-ref,*np.quantile(boot-br,[.025,.975]),mse,*np.quantile(boot,[.025,.975]),*np.quantile(mse_boot,[.025,.975]),mse-ref_mse,*np.quantile(mse_boot-ref_mse_boot,[.025,.975])]
  print(row,flush=True);rows.append(row)
pd.DataFrame(rows,columns='task model n score delta lo hi mse score_low score_high mse_low mse_high mse_delta mse_delta_low mse_delta_high'.split()).to_csv(out/'transfer_frozen.csv',index=False)
