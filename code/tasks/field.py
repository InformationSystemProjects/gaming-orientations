from estimate import *
d=read('panel').sort_values(['characterid','date'])
d['trade']=(d.raw_Trade>0).astype(int)
d['gain']=d.groupby('characterid').daily_level.diff()
rows=[]
for key in ['trade','pve_party_mean','gain']:
 t=d[d.played.eq(1)&d[key].notna()].copy()
 g=pd.factorize(t.characterid)[0]
 x=np.c_[t[A+H],pd.get_dummies(t.date,drop_first=True).values.astype(float)]
 y=t[key].values
 z=np.c_[x,y];q=pd.DataFrame(z);z-=q.groupby(g).transform('mean').values
 x,y=z[:,:-1],z[:,-1];b=np.linalg.lstsq(x,y,rcond=None)[0];h=np.linalg.pinv(x.T@x)
 u=np.zeros((g.max()+1,len(b)));np.add.at(u,g,x*(y-x@b)[:,None])
 v=h@u.T@u@h;delta=b[1]-b[0];ci=1.96*np.sqrt(v[0,0]+v[1,1]-2*v[0,1])
 rows.append([key,len(g),b[0],b[1],delta,delta-ci,delta+ci])
pd.DataFrame(rows,columns='outcome n A C diff lo hi'.split()).to_csv(root/'output/2026/field.csv',index=False)
z=d[A].values.reshape(-1,15,2)
rng=np.random.default_rng(20261128)
rows=[]
for lag in range(1,8):
 v=np.stack([(z[:,j:j+lag+1]==z[:,j:j+1]).all(axis=1) for j in range(8)],axis=1)
 w=np.column_stack([v.mean(axis=1),v.all(2).mean(axis=1)])
 draws=np.vstack([rng.multinomial(len(w),np.full(len(w),1/len(w)),100)@w/len(w) for _ in range(20)])
 for j,key in enumerate(['A','C','Both']):rows.append([lag,key,w[:,j].mean(),*np.quantile(draws[:,j],[.025,.975])])
pd.DataFrame(rows,columns='horizon term persistence lo hi'.split()).to_csv(root/'output/2026/stability.csv',index=False)
