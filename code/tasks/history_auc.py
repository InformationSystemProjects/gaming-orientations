"""Table A7f. Player-paired holdout comparisons on six historical designs."""
from locations import inputs, repo
from pathlib import Path
import os
import hashlib
from screen import read, data, fit, r, cfg
from gmcmc2026.models import prepare_model_data
from gmcmc2026.round3_prediction import resampled_auc
from server1_provenance.calendar_scores import fit_projection, score, ACTIONS
from dataclasses import replace
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

out = repo / 'output/2026/checks'
A=['PCA0_Bi_7d','PCA1_Bi_7d']
B=['PCA0_7d','PCA1_7d']
D=['DD_PC1','DD_PC2']
K=['characterid','date']

def training_basis():
    """Use five aggregate rows or recompute them from the restricted daily log."""
    ref = pd.read_csv(repo/'maps/training_projection.csv', index_col=0, float_precision='round_trip')
    path = os.environ.get('GAMING_DAILY_LOG')
    if not path:
        return ref
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1<<20), b''):
            digest.update(block)
    assert digest.hexdigest() == "3a810ad3bb62ecd899d16d74d59d2ba9d1cf075012865d47a1d36cb9f0a0afdd"
    df = pd.read_csv(path,usecols=['day']+ACTIONS,parse_dates=['day'])
    train = df[df.day.between('2011-01-17','2011-01-27')]
    assert len(train)==1836358
    basis = fit_projection(train)
    pd.testing.assert_frame_equal(basis,ref,atol=1e-9,rtol=1e-9)
    return basis

def panels(name, basis):
    short=name.startswith('complete')
    trim=name.startswith('aligned')
    tr,te=[data('2011_temporal_'+n) for n in ['train','test']]
    first='2011-01-24' if short else '2011-01-17'
    tr=replace(tr,panel=tr.panel.loc[tr.panel.date>=first].copy().reset_index(drop=True))
    te=replace(te,panel=te.panel.copy())
    frame=pd.concat([tr.panel[K],te.panel[K]],ignore_index=True)
    n=len(tr.panel)
    q=frame.merge(read('forecast_rules'),on=K,validate='1:1',how='left').iloc[:,2:]
    assert q.shape==(len(frame),9) and not q.isna().any().any()
    if not short:assert (q[frame.date=='2011-01-17']==0).all().all()
    sc=StandardScaler().fit(q.iloc[:n])
    pc=PCA(n_components=2,svd_solver='full').fit(sc.transform(q.iloc[:n]))
    dd=pc.transform(sc.transform(q))
    if not short:
        dd0=np.vstack([tr.panel[D],te.panel[D]])
        signs=np.sign((dd[:n]*dd0[:n]).sum(0))
        dd*=signs
        assert np.allclose(dd,dd0,atol=1e-6),np.max(np.abs(dd-dd0))
        dd=dd0
    else:signs=np.ones(2)
    daily=read('rule_days')
    daily=daily.loc[daily.characterid.isin(tr.panel.characterid)].copy()
    if trim:daily=daily.loc[daily.date>='2011-01-17'].copy()
    daily.date=daily.date.dt.strftime('%Y-%m-%d')
    frame.date=frame.date.dt.strftime('%Y-%m-%d')
    ac=score(frame,daily,basis,'2011-01-27')
    if name=='A7':
        orig=np.vstack([tr.panel[B],te.panel[B]])
        assert np.allclose(ac[B],orig,atol=1e-7)
        assert np.array_equal(ac[A].values,orig>0)
        ac[B]=orig
    if name=='complete':
        orig=np.vstack([tr.panel[B],te.panel[B]])
        assert np.array_equal(ac[A].values,orig>orig[:n].mean(axis=0))
        ac[B]=orig
    for ds,l,h in [(tr,0,n),(te,n,len(frame))]:
        ds.panel[A]=ac[A].values[l:h].astype(int)
        ds.panel[B]=ac[B].values[l:h]
        ds.panel[D]=dd[l:h]
    return tr,te


def evaluate(name,basis):
    tr, te = panels(name,basis)
    base = r.model_specifications(['temporal2011_engage_theory_ac'])[0]
    scores = {}
    for model, predictors in [('DD',D), ('binary',A)]:
        spec = replace(base,predictors=tuple(predictors))
        m = prepare_model_data(tr,spec,cfg)
        e = prepare_model_data(te,spec,cfg,transform=m.transform)
        if not scores:
            y = e.outcome.astype(float)
            frame = e.frame[K]
            ix,ids = pd.factorize(frame.characterid,sort=True)
            assert len(y)==80000 and len(ids)==20000
            w = np.random.default_rng(20261128).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype('int16')
        assert frame.equals(e.frame[K]) and np.array_equal(e.outcome,y)
        beta,_ = fit(m)
        z = np.column_stack([np.ones(len(e.x)),e.x,e.x_player[e.group_index]])
        p = expit(z @ beta)
        scores[model] = roc_auc_score(y,p), resampled_auc(y,p,ix,w)
    ref, draws = scores.pop('DD')
    for model,(auc,dist) in scores.items():
        yield [name,model,len(y),len(ids),auc,ref,auc-ref,*np.quantile(dist-draws,[.025,.975])]


if __name__=='__main__':
    out.mkdir(exist_ok=True)
    rows = []
    for suffix,basis in [('',pd.read_csv(inputs/'projection.csv',index_col=0)),('_archive',training_basis())]:
        for design in ['A7','aligned','complete']:
            rows.extend(evaluate(design+suffix,basis))
            print(design+suffix, rows[-1][-3:],flush=True)
    pd.DataFrame(rows,columns='design model n players score benchmark delta low high'.split()).to_csv(out/'history_auc.csv',index=False)
