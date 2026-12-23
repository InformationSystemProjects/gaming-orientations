from estimate import *
d=read('panel')
rows=[]
for key in ['played','purchase_log1p','purchase_amount_raw']:
 t=d if key=='played' else d[d.played==1]
 for c in B:
  x=t[c].values;y=t[key].values;g=pd.factorize(t.characterid)[0]
  stats=np.column_stack([np.bincount(g,weights=h) for h in [x,y,x*x,y*y,x*y,np.ones(len(g))]])
  rng=np.random.default_rng(20261128)
  def corr(z):
   u,v,a,b,k,n=z.T
   return (k-u*v/n)/np.sqrt((a-u*u/n)*(b-v*v/n))
  vals=np.concatenate([corr(rng.multinomial(len(stats),np.full(len(stats),1/len(stats)),100)@stats) for _ in range(20)])
  rows.append([key,c,corr(stats.sum(0)),*np.quantile(vals,[.025,.975])])
pd.DataFrame(rows,columns=['outcome','score','r','lo','hi']).to_csv(root/'output/2026/observed.csv',index=False)
