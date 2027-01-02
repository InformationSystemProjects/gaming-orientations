"""Supplementary survey regressions and integrated two-factor model."""
from gmcmc2026.round3_survey2 import posterior_draws,ORDINAL,ORIENTATIONS
from estimate import *
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
import arviz as az
def standard(x):return (x-x.mean(0))/x.std(0,ddof=0)
def latent(items,y,C):
 # Unit-variance correlated factors. The last row of the loading matrix
 # contains the two intention slopes. Integrate respondents' factors.
 x=np.c_[np.ones(len(y)),C];z=np.c_[items,y,x];G=z.T@z
 def f(w):
  if abs(w[0])>=.995 or np.max(abs(w[1:14]))>6:return 1.e15
  a=np.exp(w[1:7]);e=np.exp(w[7:14]);b=w[14:16];fixed=w[16:]
  L=np.zeros((7,2));L[:3,0]=a[:3];L[3:6,1]=a[3:];L[6]=b
  V=L@np.array([[1,w[0]],[w[0],1]])@L.T+np.diag(e**2)
  scatter=G[:7,:7].copy();adj=G[:7,7:]@fixed
  scatter[:,6]-=adj;scatter[6,:]-=adj;scatter[6,6]+=fixed@G[7:,7:]@fixed
  pen=a@a+e[:6]@e[:6]+(e[6]/2)**2+b@b+((fixed[0]-4)/2)**2+fixed[1:]@fixed[1:]
  return .5*(len(y)*np.linalg.slogdet(V)[1]+np.trace(np.linalg.solve(V,scatter))+pen)-w[1:14].sum()
 init=np.r_[.5,np.full(12,-.35),0.,0.,0.,4.,np.zeros(x.shape[1]-1)]
 mode=minimize(f,init,method='BFGS',options={'gtol':.0005}).x
 h=approx_derivative(lambda t:approx_derivative(f,t,abs_step=.0001).ravel(),mode,abs_step=.0001)
 chol=np.linalg.cholesky((h+h.T)/2)
 base=f(mode);results=[]
 for chain in range(4):
  rng=np.random.default_rng(20261212+chain);old=0.;v=mode;draws=[]
  for i in range(9000):
   u=rng.normal(size=len(init))/np.sqrt(rng.chisquare(12)/12)
   cand=mode+np.linalg.solve(chol.T,u)
   ratio=base-f(cand)+.5*(12+len(u))*np.log1p(u@u/12)
   if np.log(rng.random())<ratio-old:v=cand;old=ratio
   if i>=1000:draws.append(v)
  results.append(draws)
 vals=np.array(results)
 return vals[:,:,14:16],vals
def report(k,y,adjusted,draw,other=None):
 a=draw[:,:,0];c=draw[:,:,1];v=a-c if y.startswith('Engage') else c-a
 diag=az.summary({'z':draw if other is None else other,'difference':v},round_to='none')
 row=[k,y,adjusted,*[i for j in [a,c,v] for i in (j.mean(),*np.quantile(j,[.025,.975]))],diag.r_hat.max(),diag.ess_bulk.min()]
 rows.append(row);print(k,y,adjusted,np.round(row[9:],4),flush=True)
 pd.DataFrame(rows,columns='source y controls A Alo Ahi C Clo Chi diff lo hi rhat ess'.split()).to_csv(root/'output/2026/supplement.csv',index=False)
rows=[];d=read('VT1')
for source,cols in [('episode',['AgenticBeh','CommunalBeh']),('binary',['AgenticBi','CommunalBi']),('scale',['Agentic','Communal'])]:
 for y in ['Engage','Purchase']:
  scores=d[cols].values.astype(float)
  if source!='binary':scores=standard(scores)
  x=np.c_[np.ones(len(d)),scores,d.IsMMORPG]
  report(source,y,True,posterior_draws(x,d[y].values,20261212)[0][:,:,1:3])
d=read('VT2');d=d[~d.InvalidFlag].copy()
for col,levels in ORDINAL.items():d[col]=d[col].map(dict(zip(levels,range(len(levels)))))
scores=standard(d[ORIENTATIONS].values)
items=standard(d['A_Competence A_Independence A_Efficiency C_Friendliness C_Helpfulness C_Sociability'.split()].values)
for adjust in [False,True]:
 controls=d[list(ORDINAL)].values if adjust else np.empty((len(d),0))
 m=standard(d.PlayMode.values)
 for label,y,x,left in [('preference','PurchasePreference',scores,1),('mode','PurchaseIntention',np.c_[scores,m,scores*m[:,None]],4)]:
  b=posterior_draws(np.c_[np.ones(len(d)),x,controls],d[y].values,20261212)[0]
  report(label,y,adjust,b[:,:,left:left+2])
 for y in ['EngagementIntention','PurchaseIntention']:
  b,all_draws=latent(items,d[y].values,controls)
  report('latent',y,adjust,b,all_draws)
