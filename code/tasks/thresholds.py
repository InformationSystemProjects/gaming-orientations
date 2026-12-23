from estimate import *
from screen import fit
from types import SimpleNamespace
from gmcmc2026.binary_measurement2018 import frozen_cutoffs,binary_columns
results=root/'output/2026'
a=read('cohort2018')
a[['played','purchase_log1p']+A].describe().T.to_csv(results/'later_descriptives.csv')
t=read('forecast');t=t.loc[t.date<='2011-01-27']
basis=read('transfer_basis')
assert t[['characterid','date']].reset_index(drop=True).equals(basis[['characterid','date']])
thresholds,_=frozen_cutoffs(basis[B],(t[B].reset_index(drop=True)>0).astype(int).set_axis(A,axis=1))
frozen=np.asarray(binary_columns(a,thresholds))
print('Frozen shares',frozen.mean(0))
pd.DataFrame({'component':B,'frozen_share':frozen.mean(0),'local_share':a[A].mean().values}).to_csv(results/'transfer_support.csv',index=False)
d=read('panel')
matrix,y,g,labels,binary=design('main_play')
rows=[]
for label,z in [('mean',d[A].values),('median',(d[B].values>d[B].median().values).astype(int))]:
    x=matrix[:,1:].copy()
    x[:,:2]=z
    q=SimpleNamespace(group_index=g,x=x,x_player=np.zeros((g.max()+1,0)),outcome=y,spec=SimpleNamespace(family='bernoulli'))
    b,c=fit(q)
    effect=b[1]-b[2];radius=1.96*np.sqrt(c[1,1]+c[2,2]-2*c[1,2])
    rows.append([label,np.corrcoef(z.T)[0,1],effect,effect-radius,effect+radius])
print(rows)
pd.DataFrame(rows,columns='coding correlation contrast low high'.split()).to_csv(results/'thresholds.csv',index=False)
