"""Table A18b. Exploratory H3. Cluster on player throughout. Only past variables and fixed baseline traits for adjustment."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import expit
from scipy.linalg import qr
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from locations import inputs as data, repo
base=repo/'output/2026/h3_selection'
base.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(data/'panel.csv').merge(pd.read_csv(data/'players.csv'),on='characterid',validate='m:1').sort_values(['characterid','date'])
assert not d.duplicated(['characterid','date']).any()
d['day']=pd.to_datetime(d.date).dt.day-17
d['week']=d.day//7
d['A']=d.PCA0_Bi_7d;d['C']=d.PCA1_Bi_7d
d['S']=2*d.A+d.C;d['M']=d.pve_group.astype(int)
d['state']=d.played+d.M
d['y']=d.purchase_log1p
d['buy']=d.conversion.astype(float)
for col in ['state','M','buy','y','log_EngageInt','raw_Trade','daily_level']:
    for i in (1,2,3,4,5,6,7):
        d[col+str(i)]=d.groupby('characterid')[col].shift(i)
    d[col+'_prev']=d[[col+str(i) for i in range(1,8)]].mean(axis=1)
d['lag_level_miss']=d.daily_level1.isna().astype(int)
d['level_prev_miss']=d.daily_level_prev.isna().astype(int)
d['lastmode']=d.M.where(d.played==1).groupby(d.characterid).ffill().groupby(d.characterid).shift().fillna(-1)
d['history3']=d.state1*9+d.state2*3+d.state3
d['history7']=sum(d['state'+str(i)]*3**(i-1) for i in range(1,8))
d['paid_before']=(d.log_total_num_purchases_7d>0).astype(float)
d['no_weekly_login']=(d.log_total_num_login_7d==0).astype(float)
d['lt']=np.log1p(d.raw_Trade_prev)
d['new']=(d.tenure<30).astype(int)
d['prev2_M']=d.M2;d['prev3_M']=d.M3
d['dow']=d.day%7
d['pre_event']=(d.day<10).astype(int)
z=d[d.played==1].copy().reset_index(drop=True)
H=['log_total_num_login_7d','log_total_num_fatigue_exhausted_7d','log_total_num_purchases_7d']
controls=H+['male','log_tenure','new','past_engagement_1d','past_engagement_3d','past_engagement_7d','PriorMultiplayerBi','network_group_exposure_7d','PCA0_7d','PCA1_7d','paid_before','no_weekly_login','M1','prev2_M','prev3_M','M_prev','lastmode','buy1','y1','buy_prev','y_prev','lt','log_EngageInt1','log_EngageInt_prev','daily_level1','daily_level_prev','lag_level_miss','level_prev_miss']
def design(q,cols=controls):
    x=q[cols].fillna(0).astype(float).copy()
    for key in ['log_tenure',H[0],H[1],'network_group_exposure_7d','PCA0_7d','PCA1_7d','M_prev','past_engagement_7d']:
        if key in cols:x[key+'_square']=x[key]**2
    return pd.concat([x,pd.get_dummies(q.date,prefix='day',dtype=float)],axis=1)
rows=[];bal=[];cells=[]
outs=['y','buy']
def save():
    pd.DataFrame(rows,columns='design n players events outcome contrast estimate se lo hi'.split()).to_csv(base/'contrasts.csv',index=False)
    pd.DataFrame(bal,columns='design S n players M1 M0 ESS1 ESS0 maxSMD_before maxSMD_after'.split()).to_csv(base/'balance.csv',index=False)
    pd.DataFrame(cells,columns='design S outcome solo team gap'.split()).to_csv(base/'cells.csv',index=False)
def report(name,q,b,score,terms):
    g=pd.factorize(q.characterid)[0];ng=g.max()+1
    for key,v in terms.items():
        pt=v@b
        for j,y in enumerate(outs):
            inf=score[:,:,j]@v
            se=np.linalg.norm(np.bincount(g,weights=inf))*np.sqrt(ng/(ng-1))
            rows.append([name,len(q),ng,q.buy.sum(),y,key,pt[j],se,pt[j]-1.96*se,pt[j]+1.96*se])
def contrast(name,q,b,inf):
    # Average each orientation shift over both values of the other indicator.
    report(name,q,b,inf,{'C':np.array([-.5,.5,-.5,.5]),'A':np.array([-.5,-.5,.5,.5]),'C-A':np.array([0,1,-1,0]),'C_lowA':np.array([-1,1,0,0]),'C_highA':np.array([0,0,-1,1])})
def diagnostics(name,s,q,w):
    x=design(q).values
    t=q.M.values
    def diff(v):
        return np.average(x[t==1],0,v[t==1])-np.average(x[t==0],0,v[t==0])
    std=np.sqrt((x[t==1].var(0)+x[t==0].var(0))/2)
    def smd(v):return np.max(np.abs(diff(v)[std>1e-9])/std[std>1e-9])
    def ess(a):return a.sum()**2/(a@a)
    bal.append([name,s,len(t),q.characterid.nunique(),t.sum(),len(t)-t.sum(),ess(w[t==1]),ess(w[t==0]),smd(np.ones(len(t))),smd(w)])
def groups(name,q,cols=controls):
    q=q.reset_index(drop=True)
    b=np.zeros((4,2));inf=np.zeros((len(q),4,2))
    for s,a in q.groupby('S'):
        s=int(s);t=a.M.values;y=a[outs].values
        x=design(a,cols).values;x=(x-x.mean(0))/(x.std(0)+1e-12);x=np.c_[np.ones(len(x)),x]
        _,r,piv=qr(x,mode='economic',pivoting=True)
        x=x[:,piv[np.abs(r.diagonal())>1e-6]]
        def fn(u):
            v=x@u
            return np.sum(np.logaddexp(0,v)-t*v),x.T@(expit(v)-t)
        fit=minimize(fn,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':1e-7})
        assert np.max(np.abs(fit.jac))<.001,(name,s,fit.message)
        p=expit(x@fit.x)
        w=np.where(t==1,1-p,p)
        diagnostics(name,s,a,w)
        means=[]
        for m in [0,1]:
            wt=w*(t==m);mu=wt@y/wt.sum();means.append(mu)
            b[s]+=(2*m-1)*mu
            sc=(wt[:,None]*(y-mu))
            mat=x.T@((p*(1-p))[:,None]*x)
            grad=x.T@(((t==m)*p*(1-p))[:,None]*(y-mu))
            adj=((t-p)[:,None]*x)@np.linalg.pinv(mat)@grad
            inf[a.index,s]+=(2*m-1)*sc/wt.sum()-adj/wt.sum()
        for j,label in enumerate(outs):cells.append([name,s,label,means[0][j],means[1][j],b[s,j]])
    assert q.S.nunique()==4
    contrast(name,q,b,inf)
# Construct all opposite-mode day pairs within stratum, each stratum contributing n1*n0/n.
def paired(name,q,week=True):
    keys=['characterid','S']+(['week'] if week else [])
    q=q[q.groupby(keys).M.transform('nunique')==2].reset_index(drop=True)
    q['rid']=q.index;q['total']=q.groupby(keys).M.transform('size')
    pairs=q[q.M==1][keys+['rid','total']].merge(q[q.M==0][keys+['rid']],on=keys)
    b=np.zeros((4,2));inf=np.zeros((len(q),4,2))
    for s,h in pairs.groupby('S'):
        s=int(s)
        sel=q[q.S==s]
        x=design(sel)
        X=x.reindex(q.index).values
        i=h.rid_x.values;j=h.rid_y.values
        u=X[i]-X[j]
        u=u/(u.std(0)+1e-7)
        _,r,p=qr(u,mode='economic',pivoting=True)
        u=u[:,p[np.abs(r.diagonal())>1e-6]]
        f=1/h.total.values
        def fn(g):
            a=u@g
            return f@np.logaddexp(0,-a),-u.T@(f*expit(-a))
        res=minimize(fn,np.zeros(u.shape[1]),jac=True,method='BFGS',options={'gtol':1e-8})
        assert abs(res.jac).max()<1e-4
        v=expit(-u@res.x)
        w=f*v
        nt=np.bincount(i,w,len(q))+np.bincount(j,w,len(q))
        diagnostics(name,s,sel,nt[sel.index])
        y=q[outs].values
        delta=y[i]-y[j]
        b[s]=w@delta/w.sum()
        H=u.T@((w*(1-v))[:,None]*u)
        D=u.T@((w*(1-v))[:,None]*(delta-b[s]))
        score=w[:,None]*(delta-b[s]-u@np.linalg.pinv(H)@D)/w.sum()
        np.add.at(inf[:,s,:],i,score)
        for l,key in enumerate(outs):
            cells.append([name,s,key,w@y[j,l]/w.sum(),w@y[i,l]/w.sum(),b[s,l]])
    contrast(name,q,b,inf)
def aipw(q):
    q=q.reset_index(drop=True)
    x=design(q);x[['A','C']]=q[['A','C']]
    x=x.values
    t=q.M.values
    y=q[outs].values
    p=np.zeros(len(q));m=np.zeros((len(q),2,2))
    cfg=dict(max_iter=120,max_leaf_nodes=10,min_samples_leaf=100,l2_regularization=3,learning_rate=.06,random_state=124,early_stopping=False)
    k=GroupKFold(5,shuffle=True,random_state=124)
    for tr,te in k.split(x,groups=q.characterid):
        assert not set(q.characterid.iloc[tr]).intersection(q.characterid.iloc[te])
        p[te]=HistGradientBoostingClassifier(**cfg).fit(x[tr],t[tr]).predict_proba(x[te])[:,1]
        for mode in [0,1]:
            a=tr[t[tr]==mode]
            m[te,mode,0]=HistGradientBoostingRegressor(**cfg).fit(x[a],y[a,0]).predict(x[te])
            m[te,mode,1]=HistGradientBoostingClassifier(**cfg).fit(x[a],y[a,1]).predict_proba(x[te])[:,1]
    print('propensity quantiles',np.quantile(p,[0,.01,.5,.99,1]),flush=True)
    for lo in [0]:
        e=p.clip(lo,1-lo)
        psi=m[:,1]-m[:,0]+(t/e)[:,None]*(y-m[:,1])-((1-t)/(1-e))[:,None]*(y-m[:,0])
        b=np.zeros((4,2));inf=np.zeros((len(q),4,2))
        name='AIPW_'+str(lo)
        for s,a in q.groupby('S'):
            s=int(s);idx=a.index
            w=np.where(t[idx],1/e[idx],1/(1-e[idx]))
            diagnostics(name,s,a,w)
            b[s]=psi[idx].mean(0)
            inf[idx,s]=(psi[idx]-b[s])/len(a)
        contrast(name,q,b,inf)

if __name__=='__main__':
    groups('overlap',z)
    prior=z[(z.day>=7)&(z.M_prev>0)&(z.M_prev*7<z.past_engagement_7d-.01)]
    groups('both_modes_in_prior_week',prior)
    paired('paired_week',z)
    aipw(z)
    assert max(v[-1] for v in bal if v[0]!='AIPW_0')<.001
    assert len(rows)==40 and np.isfinite([v[-4:] for v in rows]).all()
    save()
