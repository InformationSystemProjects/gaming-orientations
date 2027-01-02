from estimate import *
from screen import fit
from types import SimpleNamespace
from scipy.special import ndtr
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=root/'output/2026'
d=read('panel').sort_values(['characterid','date']).reset_index(drop=True)
p=read('players')
assert len(d)==150000 and d.characterid.nunique()==len(p)==10000 and d.groupby('characterid').date.nunique().eq(15).all()
assert np.array_equal(d[A].values,d[B].values>0)
for j in [1,3,7]:
 rolling=d.groupby('characterid').played.shift().rolling(j).sum()
 assert d.loc[rolling.notna(),f'past_engagement_{j}d'].eq(rolling.dropna()).all()
assert np.allclose(np.log1p(d.purchase_amount_raw),d.purchase_log1p)
def summaries():
 m=d.merge(p,on='characterid',validate='m:1');z=m[m.played==1]
 m[['past_engagement_7d','past_engagement_3d','past_engagement_1d']+H+A].corr().to_csv(out/'history_correlations.csv')
 cols=['played','purchase_log1p','conversion','log_EngageInt']+A+B+H+['pve_group','male','log_tenure']
 m[cols].describe().T.to_csv(out/'variables.csv');m[cols].corr().to_csv(out/'correlations.csv')
 z[cols].describe().T.to_csv(out/'engaged.csv');z[cols].corr().to_csv(out/'engaged_correlations.csv')
 # Section A.1 uses all player-days. Table A17 conditions on play.
 joint = m[A].eq(1).all(axis=1)
 summary = [('both_above_mean', int(joint.sum()), len(m))]
 for flag, label in [(1, 'purchase_high_communal'), (0, 'purchase_other')]:
  purchases = z.loc[z[A[1]].eq(flag), 'conversion']
  summary.append((label, int(purchases.sum()), len(purchases)))
 shares = pd.DataFrame(summary, columns=['measure', 'count', 'total'])
 shares['share'] = shares['count'] / shares['total']
 shares.to_csv(out/'indicator_shares.csv', index=False)
 rows=[]
 for key in ['main_play','main_buy','mod_buy','days7_play','days7_buy','days7_mod_buy','replace_play','replace_buy']:
  x,_,_,names,_=design(key)
  for term,v in zip(names[1:],np.diag(np.linalg.inv(np.corrcoef(x[:,1:].T)))):rows.append([key,term,v])
 pd.DataFrame(rows,columns=['model','term','vif']).to_csv(out/'vif.csv',index=False)
 state=[]
 for j in range(1,15):
  for a in A:
   t=d.groupby('characterid')[a].shift(j);state.append([a,j,d[a].corr(t),int(t.notna().sum())])
 st=pd.DataFrame(state,columns=['term','lag','r','n']);st.to_csv(out/'persistence.csv',index=False)
 draw_persistence(d,st)

def unchanged_shares(panel):
 # Use the same eight starting dates for every horizon, as in field.py.
 states=panel[A].to_numpy().reshape(-1,15,2)
 windows=np.lib.stride_tricks.sliding_window_view(states,8,axis=1)
 same=np.logical_and.accumulate(windows[...,1:]==windows[...,:1],axis=-1)
 return np.vstack([same.mean(axis=(0,1)),same.all(axis=2).mean(axis=(0,1))])

def draw_persistence(panel,st):
 rates=unchanged_shares(panel)
 days=np.arange(1,8)
 series=['Agentic','Communal','Both']
 styles=[dict(marker='o',color='black',ls='-',mfc='black'),
         dict(marker='s',color='black',ls='--',mfc='white'),
         dict(marker='^',color='0.35',ls='-.',mfc='white')]
 with plt.rc_context({'font.family':'DejaVu Serif','font.size':10.5,'pdf.fonttype':42,
                      'axes.spines.top':False,'axes.spines.right':False,
                      'axes.linewidth':0.7,'lines.linewidth':1.35,'lines.markersize':4.5}):
  fig,(left,right)=plt.subplots(1,2,figsize=(7.8,3.12))
  fig.subplots_adjust(left=.086,right=.984,bottom=.305,top=.867,wspace=.275)
  for ax in (left,right):
   ax.set_axisbelow(True)
   ax.grid(axis='y',color='.85',lw=.55)
   ax.tick_params(direction='out',length=3,width=.7)
  for i,name in enumerate(series):
   left.plot(days,rates[i],label=name,**styles[i])
   left.text(7.2,rates[i,-1],f'{rates[i,-1]:.1%}',va='center',fontsize=10)
   if i<2:
    v=st.loc[st.term==A[i]]
    right.plot(v.lag,v.r,**styles[i])
  left.set(xlim=(.8,8.85),ylim=(.485,1.012),xticks=days,xlabel='Days of follow-up')
  left.set_yticks(np.arange(5,11)/10,[f'{x}%' for x in range(50,101,10)])
  left.set_title('A. Unchanged classifications',fontsize=11.5,weight='bold',pad=8)
  right.set(xlim=(.65,14.35),ylim=(-.09,1.012),xticks=[1,3,5,7,9,11,14],
            yticks=np.arange(6)/5,xlabel='Days between observations')
  right.axhline(0,color='.5',lw=.7,zorder=1)
  right.set_title('B. Correlation across days',fontsize=11.5,weight='bold',pad=8)
  fig.legend(*left.get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,
             handlelength=2.5,borderaxespad=.3)
  fig.savefig(out/'persistence_2026Corrected.pdf',metadata={'CreationDate':None,'Creator':None,'Producer':None})
  plt.close(fig)

def sensitivity():
 # Match days within the same player and calendar week, requiring both modes.
 z=d[d.played==1].copy()
 z['week']=pd.to_datetime(z.date).dt.isocalendar().week
 z=z[z.groupby(['characterid','week']).pve_group.transform('nunique')==2].copy()
 z['AM']=z[A[0]]*z.pve_group;z['CM']=z[A[1]]*z.pve_group
 names=A+['pve_group','AM','CM']+H+['conversion','purchase_log1p']
 v=z[names]-z.groupby(['characterid','week'])[names].transform('mean')
 rows=[]
 def record(key,theta,cov,g,vec):
  point=theta@vec;err=np.sqrt(vec@cov@vec)
  rows.append([key,len(g),len(set(g)),point,point-1.96*err,point+1.96*err])
 def cluster(score,g):
  a=np.zeros((g.max()+1,score.shape[1]));np.add.at(a,g,score);return a.T@a
 g=pd.factorize(z.characterid)[0]
 x=v[names[:-2]].values
 for c in names[-2:]:
  y=v[c].values;b=np.linalg.lstsq(x,y,rcond=None)[0];h=np.linalg.pinv(x.T@x)
  cov=h@cluster(x*(y-x@b)[:,None],g)@h
  record('within_'+c,b,cov,g,np.eye(len(b))[4]-np.eye(len(b))[3])
 # Two-step selection sensitivity using all engaged days and a probit first stage.
 x,y,g,_,_=design('main_buy');j=y>0;f=np.log(np.expm1(y[j]));a=np.where(j,1.,-1.)
 def mills(v):return np.exp(-.5*v**2)/np.sqrt(2*np.pi)/ndtr(v).clip(1.e-20)
 def opt(b):
  v=a*(x@b);return -np.log(ndtr(v).clip(1.e-20)).sum(),-x.T@(a*mills(v))
 fit1=minimize(opt,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':1e-5})
 assert np.linalg.norm(fit1.jac)<.002
 b=fit1.x;xx=np.c_[x[j],mills(x[j]@b)];theta=np.r_[b,np.linalg.lstsq(xx,f,rcond=None)[0]]
 def scores(t):
  h=len(b);v=x@t[:h];w=np.c_[x[j],mills(v[j])]
  s=np.zeros((len(x),len(t)));s[:,:h]=x*(a*mills(a*v))[:,None];s[j,h:]=w*(f-w@t[h:])[:,None];return s
 inv=np.linalg.inv(approx_derivative(lambda t:scores(t).sum(0),theta))
 cov=inv@cluster(scores(theta),g)@inv.T
 record('selection_C-A',theta,cov,g,np.eye(len(theta))[len(b)+2]-np.eye(len(theta))[len(b)+1])
 record('inverse_Mills',theta,cov,g,np.eye(len(theta))[-1])
 pd.DataFrame(rows,columns='test n players estimate lo hi'.split()).to_csv(out/'selection.csv',index=False)
def windows():
 s=read('rule_days');l=pd.read_csv(inputs/'projection.csv',index_col=0)
 x=s.set_index(['characterid','date'])[l.index]
 def feature(m,n):
  keys=pd.MultiIndex.from_arrays([m.characterid,(pd.to_datetime(m.date)-pd.Timedelta(n,'D')).dt.strftime('%Y-%m-%d')])
  return ((x.reindex(keys).fillna(0).values-l['mean'].values)/l.scale.values)@l[['PC1','PC2']].values
 rows=[];total=0
 designs=[design(k) for k in ['main_play','main_buy','mod_buy']]
 original=read('panel')
 for n in range(1,11):
  total=total+feature(original,n)
  v=total/n;ac=(v>v.mean(0)).astype(int)
  if n==7:
   assert np.array_equal(ac,original[A].values)
   assert np.allclose((v-v.mean(0))/v.std(0),original[B].values,atol=1e-7)
  for j,(matrix,y,g,labels,binary) in enumerate(designs):
   t=matrix[:,1:].copy();t[:,:2]=ac if not j else ac[original.played==1]
   if j==2:t[:,6:8]=t[:,:2]*t[:,[5]]
   q=SimpleNamespace(group_index=g,x=t,x_player=np.zeros((g.max()+1,0)),outcome=y,spec=SimpleNamespace(family='bernoulli' if binary else 'normal'))
   b,c=fit(q);i,h=[(1,2),(2,1),(8,7)][j];delta=b[i]-b[h];ci=1.96*np.sqrt(c[i,i]+c[h,h]-2*c[i,h])
   rows.append([n,j+1,delta,delta-ci,delta+ci])
 w=pd.DataFrame(rows,columns='days H diff lo hi'.split());w.to_csv(out/'window.csv',index=False)
 fig,axes=plt.subplots(1,3,figsize=(8.4,2.7))
 for j,ax in enumerate(axes):
  v=w[w.H==j+1];ax.errorbar(v.days,v['diff'],yerr=v.hi-v['diff'],fmt='ko-',ms=3,capsize=2);ax.axhline(0,color='.4',ls='--');ax.axvline(7,color='.5',ls=':');ax.set(title=['H1   Engagement','H2   Purchase','H3   Interaction'][j],xlabel='History (days)',xticks=[1,3,5,7,9,10])
 fig.tight_layout();fig.savefig(out/'windows_2026Corrected.pdf',metadata={'CreationDate':None,'Creator':None,'Producer':None});plt.close(fig)
if __name__=='__main__':summaries();sensitivity();windows()
