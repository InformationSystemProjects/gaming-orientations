from mean_pred import *
tr,te=[recode(data('2011_temporal_'+n)) for n in ['train','test']]
d=pd.concat([x.panel[['characterid','date','played']] for x in [tr,te]]).sort_values(['characterid','date'])
assert not d.duplicated(['characterid','date']).any()
d['yesterday']=d.groupby('characterid').played.shift()
assert d.yesterday.isna().sum()==d.characterid.nunique()
d=d.set_index(['characterid','date'])
for ds in [tr,te]:
 a=ds.panel;a['yesterday']=d.yesterday.reindex(pd.MultiIndex.from_frame(a[['characterid','date']])).values
 a['observed']=a.yesterday.notna().astype(int);a['yesterday']=a.yesterday.fillna(0)
sp=r.model_specifications(['temporal2011_engage_theory_ac'])[0];rows=[]
for name,cols in [('DD',D),('binary',A),('continuous',B),('DD_binary',D+A),('DD_continuous',D+B),('controls',[])]:
 spec=replace(sp,predictors=tuple(cols),controls=tuple(sp.controls)+('yesterday','observed'))
 m=prepare_model_data(tr,spec,cfg);e=prepare_model_data(te,spec,cfg,transform=m.transform)
 b,_=fit(m);p=expit(np.column_stack([np.ones(len(e.x)),e.x,e.x_player[e.group_index]])@b)
 y=e.outcome.astype(float);ix,ids=pd.factorize(e.frame.characterid,sort=True)
 w=np.random.default_rng(20261128).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype('int16')
 score=roc_auc_score(y,p);boot=resampled_auc(y,p,ix,w)
 if name=='DD':ref=score;br=boot
 row=[name,score,score-ref,*np.quantile(boot-br,[.025,.975]),np.mean((p-y)**2)]
 print(row,flush=True);rows.append(row)
 pd.DataFrame(rows,columns='model auc delta lo hi brier'.split()).to_csv(out/'lag_forecast.csv',index=False)
