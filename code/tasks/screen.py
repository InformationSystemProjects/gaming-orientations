from loader import *
from scipy.optimize import minimize,minimize_scalar
from scipy.optimize._numdiff import approx_derivative
from numba import njit
@njit
def quad(eta,y,start,s,nodes,lw):
 g=np.zeros_like(eta);total=0.;gs=0.
 v=np.empty(len(nodes));b=np.empty(len(nodes))
 for i in range(len(start)-1):
  a,z=start[i],start[i+1];m=0.
  for it in range(20):
   h=1/s**2;q=-m*h
   for j in range(a,z):
    p=1/(1+np.exp(-eta[j]-m));q+=y[j]-p;h+=p*(1-p)
   m+=min(2.,max(-2.,q/h))
   if abs(q)<1e-9:break
  for l in range(len(nodes)):
   t=m+nodes[l]/np.sqrt(h);b[l]=t
   v[l]=lw[l]-.5*(t/s)**2
   for j in range(a,z):
    e=eta[j]+t;v[l]+=y[j]*e-max(e,0.)-np.log1p(np.exp(-abs(e)))
  mx=v.max();pr=np.exp(v-mx);den=pr.sum()
  total+=mx+np.log(den)-np.log(s*np.sqrt(h))
  for l in range(len(nodes)):
   w=pr[l]/den;gs+=w*((b[l]/s)**2-1.)
   for j in range(a,z):g[j]+=w*(y[j]-1/(1+np.exp(-eta[j]-b[l])))
 return total,g,gs
def fit(m):
 ix=np.argsort(m.group_index,kind='stable');ids=m.group_index[ix]
 X=np.ascontiguousarray(np.column_stack([np.ones(len(ix)),m.x[ix],m.x_player[ids]]),dtype=float)
 y=m.outcome[ix].astype(float)
 st=np.r_[0,np.where(np.diff(ids)!=0)[0]+1,len(ids)]
 n=np.diff(st);k=X.shape[1];pen=np.r_[.16,np.ones(k-1)]
 if m.spec.family=='normal':
  Z=np.column_stack([X,y]);G=Z.T@Z;A=np.add.reduceat(Z,st[:-1],axis=0)
  def calc(logr,full=False):
   ratio=np.exp(logr);M=G-A.T@(A*(ratio/(1+n*ratio))[:,None])
   B=M[:-1,:-1];b=M[:-1,-1];beta=np.linalg.solve(B,b);var=(M[-1,-1]-beta@b)/len(y)
   if full:return beta,np.linalg.inv(B)*var
   return np.log1p(n*ratio).sum()+len(y)*np.log(var)
  return calc(minimize_scalar(calc,bounds=(-16,8),method='bounded').x,True)
 assert m.spec.family=='bernoulli'
 nodes,w=np.polynomial.hermite_e.hermegauss(15);lw=np.log(w)+nodes**2/2
 def f(t):
  s=np.exp(t[-1]);p=t[:-1];l,g,gs=quad(X@p,y,st,s,nodes,lw)
  return -l+.5*((pen*p)@p+s*s),np.r_[pen*p-X.T@g,s*s-gs]
 init=np.zeros(k+1);init[0]=np.log(y.mean()/(1-y.mean()))
 res=minimize(f,init,jac=True,method='L-BFGS-B',bounds=[(None,None)]*k+[(-6,3)],options=dict(ftol=1e-11,maxiter=150))
 if not res.success:raise RuntimeError(res.message)
 H=approx_derivative(lambda t:f(t)[1],res.x,method='2-point',abs_step=1e-5)
 return res.x[:-1],np.linalg.inv(H)[:-1,:-1]
