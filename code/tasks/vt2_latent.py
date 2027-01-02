"""Table 3 and A33. Exact Gaussian factor integration and preconditioned HMC.
The seven mode groups have different covariance matrices. Their cross-products
suffice for the likelihood. No respondent-level factor scores are plugged in.
"""
from locations import inputs,repo
from gmcmc2026.round3_survey2 import ORDINAL
import numpy as np
import pandas as pd
def std(x):return (x-x.mean(0))/x.std(0,ddof=0)
d=pd.read_csv(inputs/'VT2.csv')
d=d[~d.InvalidFlag].reset_index(drop=True)
assert len(d)==284
for c,v in ORDINAL.items():d[c]=d[c].map(dict(zip(v,range(len(v)))))
X=std(d[list(ORDINAL)].values)
m=d.PlayMode.values
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from concurrent.futures import ProcessPoolExecutor
import os
out=repo/'output/2026/vt2'
out.mkdir(exist_ok=True)
t=std(m)
W=std(d['A_Competence A_Independence A_Efficiency C_Friendliness C_Helpfulness C_Sociability'.split()].values.astype(float))
Y=d[['EngagementIntention','PurchaseIntention']].values.astype(float)
U=np.c_[np.ones(len(d)),X,t,W,Y].astype(float)
a,n=np.unique(t,return_counts=True)
gram=np.array([U[t==v].T@U[t==v] for v in a])
i=np.arange(6); j=i//3
# History affects only the sensitivity with shifted centers. Input slopes
# are on the logit and log-spending scales, never transfer field precision.
def hist():
 p=out.parent
 A=['PCA0_Bi_7d','PCA1_Bi_7d']
 def read(f):return pd.read_csv(p/(f+'.csv'),index_col=0)
 b,c=read('variables'),read('engaged')
 def post(f):return pd.read_csv(p/'posterior'/(f+'.csv'),index_col='term').estimate
 e,h=post('main_play'),post('mod_buy')
 z=h[['AM','CM']].values
 k=c.loc[A,'std'].values*Y[:,1].std()/c.loc['purchase_log1p','std']
 return np.r_[e[A].values*b.loc[A,'std'].values*np.sqrt(3)/np.pi*Y[:,0].std(),(h[A].values+c.loc['pve_group','mean']*z)*k,0.,0.,z*k*c.loc['pve_group','std']]
# Layout: 6 log loadings, Fisher z for factor correlation, 8 log SDs,
# 4 main slopes, 4 interactions, 12 factor regressions, 14 outcome
# regressions, error correlation z, then log SD trends by play mode.
def fn(x,center,width):
 # Auxiliary standard normals in restricted models integrate to one.
 restricted=np.isinf(width[19])
 if restricted:
  tmp=x[19:21].copy(); x=x.copy();x[19:21]=0.
 l=np.exp(x[:6]); r,w=np.tanh(x[[6,49]])
 R=np.array([[1,r],[r,1]])
 sd=np.exp(x[7:15]); S=x[15:19].reshape(2,2); J=x[19:23].reshape(2,2)
 G=np.vstack((np.zeros(2),x[23:35].reshape(6,2))); beta=x[35:49].reshape(7,2)
 B=np.zeros((len(a),8,2));B[:,i,j]=l;B[:,6:]=S+a[:,None,None]*J
 K=np.column_stack((a,a**2-1))[:,:(len(x)-50)//2]
 D=sd[6:]*np.exp(K@x[50:].reshape(-1,2))
 N=np.zeros((len(a),8,8));N[:,i,i]=sd[:6]**2;N[:,6,6]=D[:,0]**2;N[:,7,7]=D[:,1]**2;N[:,6,7]=N[:,7,6]=w*D.prod(1)
 BT=B.transpose(0,2,1)
 V=B@R@BT+N
 H=np.zeros((len(a),15,8));H[:,:7]=G@BT;H[:,:7,6:]+=beta;H[:,7:]=-np.eye(8)
 P=np.linalg.inv(V);GH=gram@H;T=H.transpose(0,2,1)@GH@P
 val=.5*(n@np.linalg.slogdet(V)[1]+np.trace(T,axis1=1,axis2=2).sum())
 M=(GH@P)[:,:7];F=.5*(n[:,None,None]*P-P@T)
 b=2*F@B@R+M.transpose(0,2,1)@G
 s=2*(F*N).sum(2)
 g=np.empty_like(x)
 g[:6]=b.sum(0)[i,j]*l
 g[6]=2*(BT@F@B)[:,0,1].sum()*(1-r*r)
 g[7:15]=s.sum(0)
 g[15:19]=b[:,6:].sum(0).ravel();g[19:23]=(a@b[:,6:].reshape(len(a),4))
 g[23:35]=(M@B).sum(0)[1:].ravel();g[35:49]=M[:,:,6:].sum(0).ravel()
 g[49]=2*(F[:,6,7]@D.prod(1))*(1-w*w)
 if len(x)>50:g[50:]=(K.T@s[:,6:]).ravel()
 # half-normal scales and two LKJ(2) correlations, including transform Jacobians
 h=sd**2;h[6:]/=4
 val+=.5*(l@l+h.sum())-x[:6].sum()-x[7:15].sum()-2*np.log((1-r*r)*(1-w*w))
 g[:6]+=l*l-1;g[7:15]+=h-1;g[6]+=4*r;g[49]+=4*w
 u=x-center
 val+=.5*((u/width)**2).sum();g+=u/width**2
 if restricted:
  val+=tmp@tmp/2;g[19:21]=tmp
 return val,g
# Selected specifications in Table A33. Preserve the original seed for each fit.
cases={'theory_wide':12111,'theory_history':12051,'wide':12031,'theory_curve':12081}
def setup(case):
 if case not in cases:raise ValueError(f'Unknown Table A33 specification: {case}')
 size=(54 if "curve" in case else 52)
 mu=np.zeros(size);mu[35:37]=4
 sd=np.full(size,np.inf);sd[15:49]=1;sd[35:37]=2;sd[50:]=.35
 if case!='theory_history':sd[15:23]=2
 sd[52:]=.2
 if 'theory' in case:sd[19:21]=np.inf

 if case=='theory_history':mu[15:23]=hist()
 x=np.zeros(size);x[:6]=-.3;x[6]=1;x[7:13]=-.4;x[35:37]=Y.mean(0)
 opt=minimize(fn,x,args=(mu,sd),jac=True,method='BFGS',options={'gtol':1e-5})
 x=opt.x
 H=approx_derivative(lambda q:fn(q,mu,sd)[1],x)
 L=np.linalg.cholesky(np.linalg.inv((H+H.T)/2))
 err=max(abs(fn(x+.03,mu,sd)[1]-approx_derivative(lambda q:fn(q,mu,sd)[0],x+.03).ravel()))
 print(case,opt.fun,max(abs(opt.jac)),err,flush=True)
 assert err<.001 and max(abs(opt.jac))<.001
 return (case,mu,sd,x,L)
# Use local posterior curvature to whiten HMC positions. Adapt only
# during warmup and randomize trajectory length for each proposal.
def sample(job):
 (case,mu,sd,x,L),seed,*schedule=job
 warm,keep=schedule or (1000,20000 if case in ["theory_history","theory_wide"] else 3000)
 np.seterr(all='ignore')
 rng=np.random.default_rng(seed)
 def energy(q):
  v,g=fn(x+L@q,mu,sd)
  return v,L.T@g
 q=rng.normal(size=len(x))*.6
 v,g=energy(q);eps=.15; chain=[];acc=[];div=0
 for it in range(warm+keep):
  dt=eps*rng.uniform(.88,1.12)
  p=rng.normal(size=len(x));E=v+.5*p@p
  p-=dt/2*g;u=q.copy();de=np.inf
  try:
   for _ in range(min(65,round(rng.uniform(1.2,3.)/dt))):
    u+=dt*p
    f,h=energy(u)
    if not np.isfinite(f) or f>E+1000:break
    p-=dt*h
   else:
    p+=dt/2*h;de=f+.5*p@p-E
  except np.linalg.LinAlgError: pass
  ac=np.exp(-max(de,0)) if np.isfinite(de) else 0.
  if rng.random()<ac:q,v,g=u,f,h
  if it<warm:eps=np.clip(eps*np.exp(.045*(ac-.87)),.025,.43)
  else:
   acc.append(ac);div+=int(not np.isfinite(de) or abs(de)>100)
   chain.append(x+L@q)
 if 'theory' in case:
  chain=np.array(chain);chain[:,19:21]=0
 return [case,seed,eps,np.mean(acc),div],np.asarray(chain)

# First four tests correspond to the four comparisons in Table 3.
def report(case,x):
 import arviz as az
 A,B,C,D,E,F,G,H=x[:,:,15:23].transpose(2,0,1)
 tests=[A-B,D-C,H,H-G]
 z=dict(zip(['H1','H2','CM','CM-AM','A_eng','C_eng','A_buy','C_buy','AM','r','eng_intercept','buy_intercept','eng_sd','buy_sd'],
 tests+[A,B,C,D,G,np.tanh(x[:,:,6]),x[:,:,35],x[:,:,36],np.exp(x[:,:,13]),np.exp(x[:,:,14])]))
 ds=az.convert_to_dataset(dict(x=x[:,:,np.ptp(x,axis=(0,1))>0],**z))
 diag=[case,x.shape[0],x.shape[1],float(az.rhat(ds).to_dataarray().max()),float(az.ess(ds).to_dataarray().min()),float(az.ess(ds,method='tail').to_dataarray().min())]
 rows=[[case,k,v.mean(),*np.quantile(v,[.025,.975]),(v>0).mean()] for k,v in z.items()]
 rows.append([case,'joint',np.nan,np.nan,np.nan,np.all(np.array(tests)>0,0).mean()])
 return rows,diag

def measurement_summary(x):
    """Posterior means for the item loadings and factor reliabilities."""
    loadings = np.exp(x[:, :, :6])
    residual = np.exp(2*x[:, :, 7:13])
    values = dict(zip("Competence Independence Efficiency Friendliness Helpfulness Sociability".split(),
                      loadings.transpose(2,0,1)))
    for key, block in [('omegaA',slice(0,3)),('omegaC',slice(3,6))]:
        signal = loadings[:,:,block].sum(2)**2
        values[key] = signal/(signal + residual[:,:,block].sum(2))
    values['r'] = np.tanh(x[:,:,6])
    return pd.DataFrame([(name,v.mean()) for name,v in values.items()],columns=['test','mean'])


if __name__=='__main__':
 stats=[];rows=[];checks=[]
 with ProcessPoolExecutor(min(4,os.cpu_count() or 1)) as pool:
  for name,start in cases.items():
   fit=setup(name)
   log,x=zip(*pool.map(sample,[(fit,start+s) for s in range(4)]))
   r,c=report(name,np.stack(x))
   if name=='theory_wide':
    # These diagnostics correspond to the initial 3,000 retained draws in Table A26a.
    print('Initial draw diagnostics:',report(name,np.stack(x)[:,:3000])[1],flush=True)
   if name=="theory_wide":measurement_summary(np.stack(x)).to_csv(out/"measurement.csv",index=False)
   stats.extend(log); rows.extend(r);checks.append(c)
   print(c,flush=True)
   assert c[3]<1.01 and min(c[4:])>400 and all(entry[-1]==0 for entry in log)
 for f,data,cols in [('chains',stats,'case seed stepsize acceptance divergences'),('results',rows,'case test mean lo hi Ppositive'),('checks',checks,'case chains retained maxRhat minBulk minTail')]:
  pd.DataFrame(data,columns=cols.split()).to_csv(out/(f+'.csv'),index=False)
 pd.DataFrame({'term':'A_eng C_eng A_buy C_buy AM CM'.split(),'center':hist()[[0,1,2,3,6,7]]}).to_csv(out/'historical_centers.csv',index=False)
