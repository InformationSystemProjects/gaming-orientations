"""Recreate the sampling counts, theory loadings, profile comparisons and Appendix A9."""
from estimate import *
import json
dest=root/'output/2026'
d=read('panel')
p=read('players').set_index('characterid')
t=d.pivot(index='characterid',columns='date',values='played')
pre=p.loc[t.index,sorted(c for c in p if c.startswith('played_'))]
assert pre.shape==(10000,7) and pre.isin([0,1]).all().all()
all_days=np.c_[pre.to_numpy(),t.to_numpy()]
for k in [1,3,7]:
    expected=np.stack([all_days[:,j-k:j].sum(1) for j in range(7,22)],axis=1)
    actual=d.pivot(index='characterid',columns='date',values=f'past_engagement_{k}d')
    np.testing.assert_array_equal(expected,actual)
pop=read('population')
assert pop.main_players.sum()==len(d) and pop.players.nunique()==1
a=read('forecast');b=read('cohort2018')
overlap=len(set(d.characterid)&set(a.characterid))
rows=[['eligible',int(pop.players.iloc[0]),pop.players.sum()],['main',len(p),len(d)],['remainder',int(pop.players.iloc[0])-len(p),pop.players.sum()-len(d)],['forecast',a.characterid.nunique(),len(a)],['main and forecast',overlap,overlap*15],['2018',b.characterid.nunique(),len(b)]]
pd.DataFrame(rows,columns=['sample','players','days']).to_csv(dest/'sample_sizes.csv',index=False)
w=pd.read_csv(inputs/'projection.csv',index_col=0)
e,u=np.linalg.eigh(pd.read_csv(inputs/'rule_correlation.csv',index_col=0).loc[w.index,w.index])
x=u[:,::-1][:,:2]
x=x*np.sign([x[3,0],x[1,1]])
np.testing.assert_allclose(x,w[['PC1','PC2']].values,atol=1e-7)
pd.DataFrame(x,index=w.index,columns=['Agentic','Communal']).to_csv(dest/'theory_loadings.csv')
pd.DataFrame({'component':range(1,6),'variance':e[::-1]/5,'cumulative':np.cumsum(e[::-1])/5}).to_csv(dest/'theory_variance.csv',index=False)
b=pd.read_csv(dest/'pca_loadings.csv',index_col=0).loc[['rule__'+c+'_lag7' for c in w.index]].values
rows=[]
for i in range(2):
    for j in range(2):
        r=x[:,i]@b[:,j]/np.linalg.norm(b[:,j])
        rows.append([i+1,j+1,r,abs(r),np.corrcoef(x[:,i],b[:,j])[0,1]])
pd.DataFrame(rows,columns=['theory','benchmark','Tucker','absolute_Tucker','Pearson']).to_csv(dest/'profiles.csv',index=False)
rules=read('field_rules')
rows=[]
for name,n in read('session_counts').values:
    rows.append([name,1,'',n,None])
    subset=rules[(rules.consequent==name)&(rules.antecedent!=name)].nlargest(9,'sup')
    for i,r in enumerate(subset.itertuples(),2):rows.append([name,i,r.antecedent,int(r.sup),r.conf])
pd.DataFrame(rows,columns=['consequent','rank','antecedent','support','confidence']).to_csv(dest/'focal_rules.csv',index=False)
experts=json.loads((inputs/'experts.json').read_text(encoding='utf-8-sig'))
pd.DataFrame(experts['group_labels']).T.fillna(0).astype(int).to_csv(dest/'expert_counts.csv')
