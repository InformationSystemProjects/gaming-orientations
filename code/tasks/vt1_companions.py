"""Compare standardized survey and episode scores by play companion (last two rows of Table A34 and its note)."""
import numpy as np,pandas as pd
from locations import inputs,repo
SCORES=['Agentic','Communal','AgenticBeh','CommunalBeh']
FRIENDS='Friends or guild members'

def load():
    d=pd.read_csv(inputs/'VT1.csv',float_precision='round_trip')
    d=d.merge(pd.read_csv(inputs/'VT1_play_partner.csv'),on='UserId',how='left',validate='one_to_one')
    assert len(d)==414 and d.PlayPartner.notna().all()
    return d

def groups(d):
    return {'Friends or guild members versus others':d.PlayPartner.eq(FRIENDS).to_numpy(),
            'Any companion versus alone':d.PlayPartner.ne('Alone').to_numpy()}

def contrast(x,g):
    z=(x-x.mean(0))/x.std(0)
    a,c,ae,ce=z[g].mean(0)-z[~g].mean(0)
    return np.array([a,c,c-a,ae,ce,ce-ae])

def run(draws=2000,seed=1):
    d=load();x=d[SCORES].to_numpy(float);rows=[]
    for label,g in groups(d).items():
        rng=np.random.default_rng(seed);n=len(d);boot=[]
        for _ in range(draws):
            i=rng.integers(n,size=n);boot.append(contrast(x[i],g[i]))
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        terms=[(s,t) for s in ('Survey','Episode') for t in ('Agentic','Communal','Communal minus Agentic')]
        for (s,t),e,l,h in zip(terms,contrast(x,g),lo,hi):rows.append([label,int(g.sum()),int((~g).sum()),s,t,e,l,h])
    return pd.DataFrame(rows,columns='comparison n_companion n_other scores term estimate lo hi'.split())

if __name__=='__main__':
    table=run();table.to_csv(repo/'output/2026/round3/VT1_companions.csv',index=False)
    print(table.round(3).to_string(index=False))
