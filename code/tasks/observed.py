from estimate import *
d=read('panel')
rows=[]
for key in ['played','purchase_log1p','purchase_amount_raw']:
 t=d if key=='played' else d[d.played==1]
 for c in A:
  x=t[c].values;y=t[key].values;g=pd.factorize(t.characterid)[0]
  stats=np.column_stack([np.bincount(g,weights=h) for h in [x,y,x*x,y*y,x*y,np.ones(len(g))]])
  rng=np.random.default_rng(20261128)
  def corr(z):
   u,v,a,b,k,n=z.T
   return (k-u*v/n)/np.sqrt((a-u*u/n)*(b-v*v/n))
  vals=np.concatenate([corr(rng.multinomial(len(stats),np.full(len(stats),1/len(stats)),100)@stats) for _ in range(20)])
  rows.append([key,c,corr(stats.sum(0)),*np.quantile(vals,[.025,.975])])
pd.DataFrame(rows,columns=['outcome','score','r','lo','hi']).to_csv(root/'output/2026/observed.csv',index=False)


# Table A17. Compare the same orientation indicators within each play context.
play = d.loc[d.played.eq(1)]
group, players = pd.factorize(play.characterid)
mode = play.pve_group.to_numpy()
assert (mode == (play.pve_party_mean.to_numpy() > 1)).all()
outcome = play.purchase_log1p.to_numpy()
cells = []
for key in A:
    high = play[key].to_numpy()
    for team in (0, 1):
        for flag in (0, 1):
            selected = ((mode == team) & (high == flag)).astype(float)
            cells.extend(np.bincount(group, weights=w) for w in (selected, selected*outcome))
cells = np.column_stack(cells)


def contrasts(totals):
    # Keep the player draw paired across orientations and across days.
    by_cell = totals.reshape(-1, 2, 2, 2, 2)
    means = by_cell[..., 1] / by_cell[..., 0]
    gap = means[..., 1] - means[..., 0]
    change = gap[:, :, 1] - gap[:, :, 0]
    return np.column_stack([gap[:, 0], gap[:, 1], change, change[:, 1]-change[:, 0]])


rng = np.random.default_rng(20261128)
probabilities = np.full(len(players), 1/len(players))
draws = np.vstack([contrasts(rng.multinomial(len(players), probabilities, 100) @ cells)
                   for _ in range(20)])
assert np.isfinite(draws).all()
statistics = ['A_other', 'A_team', 'C_other', 'C_team', 'A_change', 'C_change', 'C_minus_A_change']
limits = np.quantile(draws, [.025, .975], axis=0)
summary = pd.DataFrame(dict(contrast=statistics, estimate=contrasts(cells.sum(0))[0],
                            lo=limits[0], hi=limits[1]))
summary.to_csv(root/'output/2026/observed_by_mode.csv', index=False)
