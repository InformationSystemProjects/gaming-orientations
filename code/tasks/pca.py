from estimate import *
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
d=read('forecast');q=read('forecast_rules')
assert d[['characterid','date']].equals(q.iloc[:,:2])
x=q.iloc[:,2:];ix=d.date<='2011-01-27'
x=x.fillna(x[ix].median());x=StandardScaler().fit(x[ix]).transform(x)
m=PCA(svd_solver='full').fit(x[ix]);z=m.transform(x)[:,:2]
for j in range(2):
 y=d['DD_PC'+str(j+1)].values
 if np.corrcoef(y,z[:,j])[0,1]<0:z[:,j]*=-1;m.components_[j]*=-1
 print('PC',j,'max diff',abs(y-z[:,j]).max(),flush=True)
 assert np.allclose(y,z[:,j],atol=1e-6)
l=pd.DataFrame(m.components_[:2].T,index=q.columns[2:],columns=['PC1','PC2'])
l.to_csv(root/'output/2026/pca_loadings.csv')
for j,s in enumerate(B):assert abs(d.loc[ix,s].mean())<1e-7
# Evaluate retained dimensions against an independent-column permutation baseline.
rng=np.random.default_rng(20261212)
e=np.stack([np.linalg.eigvalsh(np.corrcoef(np.stack([rng.permutation(v) for v in x[ix].T])))[::-1] for _ in range(100)])
pd.DataFrame({'ratio':m.explained_variance_ratio_,'eigenvalue':m.explained_variance_ratio_*9,'null95':np.quantile(e,.95,axis=0)}).to_csv(root/'output/2026/dimension.csv',index=False)
