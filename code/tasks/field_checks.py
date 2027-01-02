"""Additional field checks for A.1 and Table A16."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from estimate import design, read, A, B, out as posterior
import sampling as sm

out = posterior.parent / 'checks'


def indicators(panel):
    d = panel.sort_values(['characterid','date'])
    scores = d[B]
    values = [scores.corr().iat[0,1]]
    values += [scores.gt(cut).corr().iat[0,1] for cut in [scores.mean(),scores.median()]]
    w = np.lib.stride_tricks.sliding_window_view(d[A].to_numpy().reshape(10000,15,2),8,axis=1)
    for i in (0,1):
        positive = w[:,:,i,0] == 1
        values.append(w[:,:,i].all(axis=-1)[positive].mean())
    return pd.DataFrame({'measure':['scores','mean_split','median_split','A_retained','C_retained'],'value':values})


def slope_draws(panel, outcome, group):
    x,y,g,names,binary = design('main_'+outcome)
    pl = read('players').set_index('characterid')
    d = panel if binary else panel[panel.played==1]
    assert np.array_equal(g,pd.factorize(d.characterid)[0])
    if group == 'tenure':
        assert pl.tenure.median()==21
        v = d.characterid.map(pl.tenure.ge(pl.tenure.median()).astype(float)).to_numpy()
        base = np.column_stack([x,v])
    elif group == 'avatar':
        # The interaction multiplies each indicator by male (female = 0, male = 1).
        # Its coefficient is the male slope minus the female slope.
        v = d.characterid.map(pl.male).to_numpy()
        assert names[1:3] == A and np.array_equal(x[:,1:3], d[A].to_numpy())
        assert set(np.unique(v)) == {0, 1}
        # The main effect is centered over players in this estimation sample.
        mean_male = pl.loc[d.characterid.unique(), 'male'].mean()
        np.testing.assert_allclose(x[:, names.index('male')], v - mean_male, atol=1e-12)
        base = x
    else:
        raise ValueError(group)
    z = np.ascontiguousarray(np.column_stack([base,x[:,1:3]*v[:,None]]))
    def chain(j):
        if binary:
            return sm.fit_chain(z,y,g,20261212+j,1000,3000,True,(14,22))[0]
        return sm.fit_gaussian(z,y,g,20261212+j)
    with ThreadPoolExecutor(max_workers=4) as pool:
        b = np.stack(list(pool.map(chain,range(4))))
    return b[:,:,1],b[:,:,2],b[:,:,base.shape[1]],b[:,:,base.shape[1]+1],len(y)


def avatar_summary(panel):
    rows = []
    for outcome in ('play', 'buy'):
        _, c, _, gap, n = slope_draws(panel, outcome, 'avatar')
        for term, v in [('female_C', c), ('male_C', c + gap), ('male_minus_female_C', gap)]:
            rows.append([outcome, term, n, v.mean(), *np.quantile(v, [.025, .975])])
    return pd.DataFrame(rows, columns='outcome term n estimate lo hi'.split())


def tenure(panel, outcome):
    binary = outcome=='play'
    a,c,u,v,n = slope_draws(panel, outcome, 'tenure')
    for group,gap in [('below',a-c), ('at_or_above',a+u-c-v)]:
        diff = gap if binary else -gap
        yield [outcome,group,n,diff.mean(),*np.quantile(diff,[.025,.975])]


if __name__=='__main__':
    out.mkdir(exist_ok=True)
    panel = read('panel')
    indicators(panel).to_csv(out/'indicators.csv', index=False)
    avatar_summary(panel).to_csv(out/'avatar.csv', index=False)
    rows = [row for key in ['play','buy'] for row in tenure(panel,key)]
    pd.DataFrame(rows,columns='outcome tenure n estimate lo hi'.split()).to_csv(out/'tenure.csv',index=False)
