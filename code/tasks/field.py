from estimate import *
d=read('panel').sort_values(['characterid','date'])
z=d[A].values.reshape(-1,15,2)
rng=np.random.default_rng(20261128)
rows=[]
for lag in range(1,8):
 v=np.stack([(z[:,j:j+lag+1]==z[:,j:j+1]).all(axis=1) for j in range(8)],axis=1)
 w=np.column_stack([v.mean(axis=1),v.all(2).mean(axis=1)])
 draws=np.vstack([rng.multinomial(len(w),np.full(len(w),1/len(w)),100)@w/len(w) for _ in range(20)])
 for j,key in enumerate(['A','C','Both']):rows.append([lag,key,w[:,j].mean(),*np.quantile(draws[:,j],[.025,.975])])
pd.DataFrame(rows,columns='horizon term persistence lo hi'.split()).to_csv(root/'output/2026/stability.csv',index=False)
