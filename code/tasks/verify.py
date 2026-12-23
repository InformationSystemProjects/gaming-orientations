from estimate import *
import json
keys=['characterid','date']
l=pd.read_csv(inputs/'projection.csv',index_col=0)
from server1_provenance.calendar_scores import score
counts=read('rule_days')
for name,count in [('panel',10000),('forecast',20000)]:
    d=read(name)
    p=read('players' if name=='panel' else 'forecast_players')
    assert len(d)==count*15 and not d.duplicated(keys).any() and set(p.characterid)==set(d.characterid) and len(p)==count
    assert d.groupby('characterid').date.size().eq(15).all()

    t=np.ones(len(d),bool) if name=='panel' else (d.date<='2011-01-27').values
    predicted=score(d,counts,l,None if name=='panel' else '2011-01-27')
    z=predicted[B].values
    assert np.array_equal(predicted[A].values,d[B].values>0)
    print(name,len(d),d.played.sum(),d.conversion.sum(),np.abs(z-d[B].values).max(0),d[B][t].mean().values,flush=True)
    assert np.allclose(z,d[B].values,atol=1e-7)
    if name=='panel':
        assert np.allclose(z,d[B].values,atol=1e-7) and np.array_equal(d[A].values,z>0)
        h=d.sort_values(keys)
        for j in [1,3,7]:
            v=h[f'past_engagement_{j}d']
            assert v.isin(range(j+1)).all()
            reconstructed=h.groupby('characterid').played.shift().rolling(j).sum()
            assert v[reconstructed.notna()].eq(reconstructed.dropna()).all()
        assert (h.past_engagement_1d<=h.past_engagement_3d).all() and (h.past_engagement_3d<=h.past_engagement_7d).all()
        assert np.allclose(np.log1p(d.purchase_amount_raw),d.purchase_log1p)
    else:
        for n in ['forecast_rules','transfer_basis']:
            q=read(n)
            assert len(q)==len(q.merge(d if n=='forecast_rules' else d[t],on=keys,validate='1:1'))==(len(d) if n=='forecast_rules' else t.sum())
            print(n,len(q),len(q.merge(d,on=keys,validate='1:1')))
a=read('cohort2018');b=read('transfer2018')
assert len(a)==len(b)==len(a.merge(b,on=keys,validate='1:1'))
# Table A6. Reconstruct the same-day categories using the released event maxima.
from mode2018 import coverage, CASES
counts18=coverage(a)
pd.testing.assert_frame_equal(counts18,pd.read_csv(out.parent/'mode2018.csv'))
assert len(a)==73710 and a.characterid.nunique()==1170
assert a.groupby('characterid').date.nunique().eq(63).all()
assert a.loc[a.shop_day_match.eq(0),'characterid'].nunique()==3
assert (a[A].values==(a[B].values>a[B].mean().values)).all()
assert counts18.set_index('model')[['days','players','team_days','no_event_days']].values.tolist()==[
    [13705,1166,4614,4301], [13635,1163,4551,4298], [13635,1163,4551,4298],
    [9337,1067,4551,0], [13635,1163,4548,4959], [13635,1163,4548,4959], [8676,1040,4548,0]]
for row in counts18.itertuples():
    z=pd.read_csv(out/(row.model+'.csv')).set_index('term')
    assert z.model.eq(row.model).all() and z.n.eq(row.days).all() and z.players.eq(row.players).all()
    assert z.draws.eq(2000).all() and z.chains.eq(4).all()
    assert z.index.is_unique and (z.lo<z.hi).all()
    np.testing.assert_allclose(z.at['interaction','estimate'],z.at['CM','estimate']-z.at['AM','estimate'],atol=1e-10)
    assert ('no_event' in z.index)==(row.reference=='separate')
print('A6: focal-day team play and stage checks passed')
files=list(out.glob('*.csv'))
u=pd.concat([pd.read_csv(f) for f in files])
print(len(files),u.rhat.max(),u.ess.min(),u.grid_gap.max())
assert len(files)==u.model.nunique()==29+len(CASES) and u.chains.eq(4).all() and u.rhat.lt(1.01).all() and u.ess.gt(400).all()
assert len(read('VT1'))==414 and len(read('VT2'))==417
print(json.loads((root/'output/2026/round3/VT1_checks.json').read_text())['diagnostics'])

diag=json.loads((root/'output/2026/round3/VT1_checks.json').read_text())['diagnostics']
assert diag['chains']==4 and diag['divergences']==0 and diag['max_rhat']<1.01
h3=pd.read_csv(root/'output/2026/h3_selection/contrasts.csv')
assert len(h3)==40 and not h3.duplicated(['design','outcome','contrast']).any()
assert h3.groupby('design').n.first().to_dict()==dict(overlap=59196,both_modes_in_prior_week=12901,paired_week=22399,AIPW_0=59196)

# VT2. The interval for a difference is computed on paired posterior draws.
vdir=root/'output/2026/vt2'
v=pd.read_csv(vdir/'results.csv').pivot(index='case',columns='test',values='mean')
diag=pd.read_csv(vdir/'checks.csv').set_index('case')
ch=pd.read_csv(vdir/'chains.csv')
assert set(v.index)==set(diag.index)==set(ch.case)=={'theory_wide','theory','theory_history','wide','theory_curve'}
assert ch.groupby('case').size().eq(4).all() and ch.divergences.eq(0).all()
assert diag.chains.eq(4).all() and diag.maxRhat.lt(1.01).all() and diag[['minBulk','minTail']].gt(400).all().all()
for key,left,right in [('H1','A_eng','C_eng'),('H2','C_buy','A_buy'),('CM-AM','CM','AM')]:
    np.testing.assert_allclose(v[key],v[left]-v[right],atol=1e-9)
vt=read('VT2').query('InvalidFlag == False')
assert len(vt)==284 and vt.PlayMode.mode().tolist()==[5]
assert vt.groupby('PlayMode').PurchaseIntention.std().loc[[1,5]].round(2).tolist()==[2.07,1.08]
assert vt[['EngagementIntention','PurchaseIntention']].mean().round(2).tolist()==[5.38,4.51]
print('VT2 checks passed',v.loc['theory_wide',['H1','H2','CM','CM-AM']].round(3).to_dict())

# VT1: independently reconstruct mean matching minus mean crossed correlations.
vt1 = read('VT1')
avg = pd.read_csv(root/'output/2026/round3/VT1_average_gap.csv')
assert len(avg) == 4 and set(avg.method)=={"Phi","Spearman"} and not avg.duplicated(['sample','method']).any()
for row in avg.itertuples():
    sub = vt1 if row.sample == 'All' else vt1[vt1.IsMMORPG == 1]
    assert row.n == len(sub)
    cols = ['AgenticBiSur','CommunalBiSur','AgenticBi','CommunalBi'] if row.method == 'Phi' else ['Agentic','Communal','AgenticBeh','CommunalBeh']
    mat = sub[cols].corr(method='spearman' if row.method=='Spearman' else 'pearson').values
    gap = (mat[0,2] + mat[1,3] - mat[0,3] - mat[1,2])/2
    np.testing.assert_allclose(gap,row.estimate,atol=1e-12)
    assert row.lo < row.estimate < row.hi and 0 < row.p_two_sided <= 1
print('VT1: all four average gaps verified.')
