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
        assert not any(name.startswith('round3_') for name in d)
        assert np.allclose(z,d[B].values,atol=1e-7) and np.array_equal(d[A].values,z>0)
        # The joint share uses all days, while purchase rates condition on play.
        shares = pd.read_csv(out.parent/'indicator_shares.csv').set_index('measure', verify_integrity=True)
        assert d.groupby(A).ngroups == 4
        days = d.loc[d.played.eq(1)]
        totals = days.groupby(A[1]).conversion.agg(['sum', 'size'])
        expected = [[d[A].prod(axis=1).sum(), len(d)], totals.loc[1].tolist(), totals.loc[0].tolist()]
        order = ['both_above_mean', 'purchase_high_communal', 'purchase_other']
        assert set(shares.index) == set(order)
        assert np.array_equal(shares.loc[order, ['count', 'total']], expected)
        assert np.allclose(shares.share, shares['count']/shares.total, rtol=0, atol=1e-12)
        from upstream import check_level
        check_level(d)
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
from mode2018 import coverage
counts18=coverage(a)
pd.testing.assert_frame_equal(counts18,pd.read_csv(out.parent/'mode2018.csv'))
assert len(a)==73710 and a.characterid.nunique()==1170
assert a.groupby('characterid').date.nunique().eq(63).all()
assert a.shop_day_match.eq(1).all()
assert a.played.sum()==13772 and a.purchase_log1p.gt(0).sum()==7555
assert a.shop_transactions.sum()==50029
assert a.shop_transactions.gt(0).eq(a.purchase_log1p.gt(0)).all()
assert a[keys].equals(b[keys])
# Both analyses read the same purchase history from the cohort panel.
assert set(a).intersection(b)==set(keys)
assert 'log_total_num_purchases_7d' in a
daily=a.sort_values(keys)
history=daily.groupby('characterid').shop_transactions.transform(lambda x:x.shift(1).rolling(7).sum())
have=history.notna()
assert have.sum()==1170*56
np.testing.assert_allclose(np.log1p(history[have]),daily.loc[have,'log_total_num_purchases_7d'],atol=1e-10)
assert (a[A].values==(a[B].values>a[B].mean().values)).all()
assert counts18.set_index('model')[['days','players','team_days','no_event_days']].values.tolist()==[
    [13772,1166,4670,4301], [13772,1166,4670,4301],
    [9471,1070,4670,0]]
for row in counts18.itertuples():
    z=pd.read_csv(out/(row.model+'.csv')).set_index('term')
    assert z.model.eq(row.model).all() and z.n.eq(row.days).all() and z.players.eq(row.players).all()
    assert z.draws.eq(3000).all() and z.chains.eq(4).all()
    assert z.index.is_unique and (z.lo<z.hi).all()
    np.testing.assert_allclose(z.at['interaction','estimate'],z.at['CM','estimate']-z.at['AM','estimate'],atol=1e-10)
    assert ('no_event' in z.index)==(row.reference=='separate')
print('A6: focal-day team play checks passed')
files=list(out.glob('*.csv'))
u=pd.concat([pd.read_csv(f) for f in files])
print(len(files),u.rhat.max(),u.ess.min(),u.grid_gap.max())
assert {p.stem for p in files} == set(u.model) == set(MODELS)
assert u.draws.ge(3000).all() and u.chains.eq(4).all() and u.rhat.lt(1.01).all() and u.ess.gt(400).all()
assert len(read('VT1'))==414 and len(read('VT2'))==417

h3=pd.read_csv(root/'output/2026/h3_selection/contrasts.csv')
assert len(h3)==12 and not h3.duplicated(['design','outcome','contrast']).any()
assert h3.groupby('design').n.first().to_dict()==dict(overlap=59196,both_modes_in_prior_week=12901,paired_week=22399,AIPW_0=59196)

# VT2. The interval for a difference is computed on paired posterior draws.
vdir=root/'output/2026/vt2'
v=pd.read_csv(vdir/'results.csv').pivot(index='case',columns='test',values='mean')
diag=pd.read_csv(vdir/'checks.csv').set_index('case')
ch=pd.read_csv(vdir/'chains.csv')
assert set(v.index)==set(diag.index)==set(ch.case)=={'theory_wide','theory_history','wide','theory_curve'}
assert diag.retained.to_dict()=={'theory_wide':20000,'theory_history':20000,'wide':3000,'theory_curve':3000}
assert ch.groupby('case').size().eq(4).all() and ch.divergences.eq(0).all()
assert diag.chains.eq(4).all() and diag.maxRhat.lt(1.01).all() and diag[['minBulk','minTail']].gt(400).all().all()
for key,left,right in [('H1','A_eng','C_eng'),('H2','C_buy','A_buy'),('CM-AM','CM','AM')]:
    np.testing.assert_allclose(v[key],v[left]-v[right],atol=1e-9)
vt=read('VT2').query('InvalidFlag == False')
assert len(vt)==284 and vt.PlayMode.mode().tolist()==[5]
assert vt.groupby('PlayMode').PurchaseIntention.std().loc[[1,5]].round(2).tolist()==[2.07,1.08]
assert vt[['EngagementIntention','PurchaseIntention']].mean().round(2).tolist()==[5.38,4.51]
# A33 centers use the current field fits and the 284 screened respondents.
# Rebuild them from the panel, independently of the summary tables read by vt2_latent.
def check_field_centers(panel, survey):
    play = panel.loc[panel.played.eq(1)]
    beta = pd.read_csv(out/'main_play.csv', index_col='term').estimate
    shop = pd.read_csv(out/'mod_buy.csv', index_col='term').estimate
    eng_scale = survey.EngagementIntention.std(ddof=0) * np.sqrt(3) / np.pi
    buy_scale = survey.PurchaseIntention.std(ddof=0) / play.purchase_log1p.std()
    share = play.pve_group.mean()
    expected = {}
    for tag, col in zip(('A','C'), ('PCA0_Bi_7d','PCA1_Bi_7d'), strict=True):
        interaction = shop[tag+'M']
        scale = buy_scale * play[col].std()
        expected[tag+'_eng'] = beta[col] * panel[col].std() * eng_scale
        expected[tag+'_buy'] = (shop[col] + share * interaction) * scale
        expected[tag+'M'] = interaction * scale * play.pve_group.std()
    saved = pd.read_csv(vdir/'historical_centers.csv').set_index('term',verify_integrity=True).center
    assert set(saved.index) == set(expected)
    np.testing.assert_allclose(saved.loc[list(expected)],list(expected.values()),atol=1e-12,rtol=0)
    print('A33 prior centers match the current field fits and survey scales.')
check_field_centers(read('panel'), vt)
print('VT2 checks passed',v.loc['theory_wide',['H1','H2','CM','CM-AM']].round(3).to_dict())

# VT1: independently reconstruct mean matching minus mean crossed correlations.
vt1 = read('VT1')
# Count questionnaire entries separately from the actions each entry represents.
mapping = pd.read_csv(root/'output/2026/round3/VT1_recall_action_mapping.csv', keep_default_na=False)
sizes = {label: len(tokens.split(';')) if tokens else 0 for label, tokens in mapping.itertuples(index=False)}
vt1_counts = vt1[[f'Act{i}' for i in range(1, 11)]].apply(lambda col: col.str.strip().map(sizes))
assert vt1_counts.notna().all().all() and vt1_counts.gt(0).sum(axis=1).value_counts().to_dict() == {4: 409, 5: 5}
vt1_checks = json.loads((root/'output/2026/round3/VT1_checks.json').read_text(encoding='utf-8'))
assert vt1_counts.sum(axis=1).ge(5).sum() == vt1_checks['reliability_sample']['n'] == 327
assert [row['n'] for row in vt1_checks['reliability']] == [327, 327]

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
import vt1_companions
saved = pd.read_csv(root/'output/2026/round3/VT1_companions.csv')
partner = vt1_companions.load()
for label, group in vt1_companions.groups(partner).items():
    part = saved[saved.comparison == label]
    assert len(part) == 6 and (part.n_companion == group.sum()).all() and (part.n_other == (~group).sum()).all()
    np.testing.assert_allclose(part.estimate, vt1_companions.contrast(partner[vt1_companions.SCORES].to_numpy(float), group), atol=1e-12)
    assert ((part.lo < part.estimate) & (part.estimate < part.hi)).all()
print('VT1: play companion contrasts verified.')

# Verify the supplementary aggregate outputs using the same inputs and schedules.
from diagnostics import summarize
holdout=pd.read_csv(out.parent/'prediction/purchase_models/diagnostics.csv')
assert len(holdout)==3 and holdout.chains.eq(4).all() and holdout.draws.ge(3000).all()
assert holdout.max_rhat.lt(1.01).all() and holdout.min_ess.gt(400).all()
controls=pd.read_csv(out.parent/'checks/two_part_controls.csv')
assert controls.chains.eq(4).all() and controls.warmup.ge(1000).all() and controls.draws.ge(3000).all()
assert controls.max_rhat.lt(1.01).all() and controls.min_ess.gt(400).all()
all_diag = summarize()
assert all_diag.max_rhat.lt(1.01).all() and all_diag.min_bulk_ess.gt(400).all()
from field_checks import indicators
checks = out.parent/'checks'
pd.testing.assert_frame_equal(summarize(),pd.read_csv(checks/'diagnostics.csv'),check_dtype=False)
pd.testing.assert_frame_equal(indicators(read('panel')),pd.read_csv(checks/'indicators.csv'))
history = pd.read_csv(checks/'history_auc.csv')
assert len(history)==6 and not history.duplicated(['design','model']).any()
assert history.model.eq('binary').all()
assert set(history.design)=={d+s for d in ('A7','aligned','complete') for s in ('','_archive')}
assert history.players.eq(20000).all() and history.n.eq(80000).all()
np.testing.assert_allclose(history.score-history.benchmark,history.delta,atol=1.e-12)
assert ((history.low<history.delta)&(history.delta<history.high)).all()
runs = pd.read_csv(checks/'field_refits.csv')
assert len(runs)==6 and runs.run.eq('prior').all()
assert runs.warmup.ge(1000).all() and runs.draws.ge(3000).all()
assert runs.max_rhat.max()<1.01 and runs.min_ess.min()>400
for model in ['main_buy','main_play']:
    priors=runs[(runs.model==model)&(runs.run=='prior')].set_index('prior_scale')
    assert sorted(priors.index)==[.5,1.,2.]
    base=pd.read_csv(out/(model+'.csv')).set_index('term')
    fields=['estimate','lo','hi']
    np.testing.assert_allclose(priors.loc[1.,fields].astype(float),base.loc['contrast',fields].astype(float),atol=1.e-6)
tenure=pd.read_csv(checks/'tenure.csv')
assert len(tenure)==4 and not tenure.duplicated(['outcome','tenure']).any()
full=pd.read_csv(checks/'full_survey.csv')
assert len(full)==2 and full.n.eq(len(read('VT2'))).all()
for frame,field in [(runs,'estimate'),(tenure,'estimate'),(full,'contrast')]:
    assert ((frame.lo<frame[field])&(frame[field]<frame.hi)).all()
print('Additional field, survey, history and prior checks passed.')

# Field correlations use the same two indicators as the main regressions.
panel = read('panel')
players = read('players')
forecast_players = read('forecast_players')
for people, count, expected in [(players, 10000, 7279), (forecast_players, 20000, 14583)]:
    assert people.characterid.is_unique and len(people) == count
    assert people.male.isin([0, 1]).all() and people.male.sum() == expected
    assert np.isfinite(people.log_tenure).all()
common = players.merge(forecast_players, on='characterid', validate='1:1', suffixes=('_main', '_forecast'))
assert len(common) == 1173
for col in ['male', 'log_tenure']:
    np.testing.assert_array_equal(common[col+'_main'], common[col+'_forecast'])
avatar = pd.read_csv(checks/'avatar.csv').set_index(['outcome','term'], verify_integrity=True)
assert len(avatar)==6 and ((avatar.lo < avatar.estimate) & (avatar.estimate < avatar.hi)).all()
for outcome, n in [('play',len(panel)), ('buy',panel.played.sum())]:
    group = avatar.loc[outcome]
    assert group.n.eq(n).all()
    s = group.estimate
    np.testing.assert_allclose(s.male_minus_female_C, s.male_C-s.female_C, atol=1e-10)
print('Avatar coding, overlap and paired Communal slope differences verified.')
assert players.tenure.ge(0).all()
np.testing.assert_allclose(np.log1p(players.tenure),players.log_tenure)
corr = pd.read_csv(out.parent/'observed.csv').set_index(['outcome','score'],verify_integrity=True)
assert len(corr)==6
# Use the recorded daily party indicator for every 2011 play-context comparison.
play=panel.loc[panel.played.eq(1)]
assert len(play)==59196 and play.pve_group.value_counts().to_dict()=={0:31740,1:27456}
assert panel.pve_group.eq(panel.pve_party_mean.gt(1)&panel.played.eq(1)).all()
ordered=panel.sort_values(['characterid','date'])
days=ordered.pve_group.to_numpy().reshape(10000,15)
previous=np.lib.stride_tricks.sliding_window_view(days,7,axis=1)[:,:-1].max(axis=-1)
np.testing.assert_array_equal(previous,ordered.PriorMultiplayerBi.to_numpy().reshape(10000,15)[:,7:])
mode_stats=pd.read_csv(out.parent/'observed_by_mode.csv').set_index('contrast',verify_integrity=True)
gaps={}
for tag,column in zip(('A','C'),A,strict=True):
    means=play.groupby(['pve_group',column]).purchase_log1p.mean().unstack()
    for flag,context in enumerate(('other','team')):
        gaps[tag+'_'+context]=means.loc[flag,1]-means.loc[flag,0]
    gaps[tag+'_change']=gaps[tag+'_team']-gaps[tag+'_other']
gaps['C_minus_A_change']=gaps['C_change']-gaps['A_change']
assert set(mode_stats.index)==set(gaps)
for k,v in gaps.items():
    row=mode_stats.loc[k]
    np.testing.assert_allclose(row.estimate,v,atol=1e-12,rtol=0)
    assert row.lo<v<row.hi
print('Checked 2011 team days, prior-week indicators and unadjusted purchase contrasts.')
for outcome in ('played','purchase_log1p','purchase_amount_raw'):
    sample = panel if outcome=='played' else panel[panel.played.eq(1)]
    for key in A:
        v=corr.loc[(outcome,key)]
        np.testing.assert_allclose(v.r,sample[outcome].corr(sample[key]),atol=1e-10)
        assert v.lo < v.r < v.hi

# The five specifications in Panels A and B of A14 use three distinct risk sets.
fit = pd.read_csv(checks/'recent_play.csv')
assert not fit.duplicated(['panel','model','term']).any()
assert len(fit)==130 and fit.warmup.eq(1000).all() and fit.draws.eq(3000).all()
assert fit.chains.eq(4).all() and fit.rhat.lt(1.01).all() and fit.ess.gt(400).all()
assert ((fit.lo < fit.estimate) & (fit.estimate < fit.hi)).all()
for label in ['A','B']:
    eligible = panel if label=='A' else panel[panel.past_engagement_7d.gt(0)]
    played = eligible[eligible.played.eq(1)]
    for suffix in ['play','buy','mod_buy','convert','amount']:
        sample = eligible if suffix=='play' else played
        if suffix=='amount':
            sample = sample[sample.conversion.eq(1)]
        f=fit[(fit.panel==label)&(fit.model=='days7_'+suffix)].set_index('term')
        assert f.n.eq(len(sample)).all() and f.players.eq(sample.characterid.nunique()).all()
        assert 'past_engagement_7d' in f.index
        e=f.estimate
        gap=e[A[0]]-e[A[1]]
        np.testing.assert_allclose(e['contrast'],gap if suffix=='play' else -gap,atol=1e-10)
        if suffix=='mod_buy':
            np.testing.assert_allclose(e['interaction'],e['CM']-e['AM'],atol=1e-10)

# Both fixed model families use the same counts, measured before the prediction day.
config=json.loads((root/'tasks/design.json').read_text())
for key,model in config['spec'].items():
    if key.startswith('transfer2018_'):
        assert model['controls']==['log_total_num_login_7d','log_total_num_purchases_7d']
# Table A8 gives marginal intervals, not intervals for model differences.
pred=out.parent/'prediction'
fixed=pd.read_csv(pred/'transfer_frozen.csv').set_index(['task','model'],verify_integrity=True)
incidence=pd.read_csv(pred/'transfer_conversion.csv').set_index(['mode','representation'],verify_integrity=True)
for model,rep in [('binary','A/C'),('DD','DD-PCA-2')]:
    play=fixed.loc[('engage',model)]
    pay=fixed.loc[('purchase',model)]
    buy=incidence.loc[('frozen',rep)]
    assert play.n==73710 and pay.n==buy.n==13772
    for row,metric in [(play,'score'),(play,'mse'),(pay,'score'),(buy,'auc')]:
        assert row[metric+'_low'] < row[metric] < row[metric+'_high']
    np.testing.assert_allclose(play.delta,play.score-fixed.at[('engage','DD'),'score'],atol=1e-10)
assert fixed.loc[('engage','binary'),'lo'] < fixed.loc[('engage','binary'),'delta'] < fixed.loc[('engage','binary'),'hi']
paired=pd.read_csv(pred/'transfer_paired_conversion.csv').set_index(['mode','metric','representation','comparator'])
gap=paired.loc[('frozen','AUC','A/C','DD-PCA-2')]
np.testing.assert_allclose(gap.difference,incidence.at[('frozen','A/C'),'auc']-incidence.at[('frozen','DD-PCA-2'),'auc'])
assert gap.lo95 < gap.difference < gap.hi95
assert set(fixed.index.get_level_values('model'))=={'binary','DD'}
representations={'A/C','DD-PCA-2'}
assert set(incidence.index.get_level_values('representation'))==representations
assert set(paired.index.get_level_values('representation'))=={'A/C'}
assert set(paired.index.get_level_values('comparator'))=={'DD-PCA-2'}
eng=fixed.loc[('engage','binary')]
np.testing.assert_allclose(eng.mse_delta,eng.mse-fixed.at[('engage','DD'),'mse'])
assert eng.mse_delta_low < eng.mse_delta < eng.mse_delta_high
print('Verified indicator correlations, both A14 samples, eight A8 intervals and the paired engagement Brier score difference.')

# Section 4.8 and Appendix A.5 use the same nine actions in both cohorts.
from build_raw_counts import validate_counts
from loader import read as read_dates
keys9 = pd.concat([read_dates(k)[keys] for k in ('forecast', 'cohort2018')], ignore_index=True)
validate_counts(read_dates('raw_counts'), keys9)
assert list(read_dates('transfer2018')) == keys + ['DD_PC1', 'DD_PC2']
assert list(read_dates('forecast')) == keys + ['played','purchase_log1p','conversion','log_EngageInt',
    'log_total_num_login_7d','log_total_num_fatigue_exhausted_7d','log_total_num_purchases_7d',
    'PCA0_7d','PCA1_7d','DD_PC1','DD_PC2']
counts = pd.read_csv(pred/'raw_counts.csv').set_index(['year','task','metric','model'], verify_integrity=True)
assert len(counts) == 33 and set(counts.index.get_level_values('model')) == {'binary','DD','counts'}
assert ((counts.score_low < counts.score) & (counts.score < counts.score_high)).all()
for (year, task, metric, model), row in counts.iterrows():
    play = task in ('engage','engagement_intensity')
    assert row.n == {2011: (80000, 24104), 2018: (73710, 13772)}[year][0 if play else 1]
    np.testing.assert_allclose(row.ac_minus, counts.at[(year,task,metric,'binary'),'score'] - row.score, atol=1e-10)
    if model == 'counts':
        assert row.ac_minus_low < row.ac_minus < row.ac_minus_high
saved = pd.read_csv(pred/'prediction.csv')
for row in saved.itertuples():
    np.testing.assert_allclose(counts.at[(2011,row.task,row.metric,row.model),'score'], row.score, atol=1e-5)
print('Verified the nine-action robustness check in both cohorts.')

# Table A4a uses exactly the main samples and replaces only the two indicators and their interactions.
import support_weights as sw
revised = sw.panel_with_support()
baseline = read('panel')
weighted = pd.read_csv(sw.RESULT).set_index('model', verify_integrity=True)
assert set(weighted.index) == set(sw.MODELS)
for name in sw.MODELS:
    x, y, g, terms, binary = design(name, baseline)
    xx, yy, gg, same_terms, same_binary = design(name, revised)
    assert terms == same_terms and binary == same_binary
    fixed = [i for i, term in enumerate(terms) if term not in [*A, 'AM', 'CM']]
    np.testing.assert_array_equal(x[:, fixed], xx[:, fixed])
    np.testing.assert_array_equal(y, yy)
    np.testing.assert_array_equal(g, gg)
    row = weighted.loc[name]
    assert row.n == len(y) and row.players == len(set(g))
    assert row.chains == 4 and row.draws == 3000
    assert row.lo < row.estimate < row.hi and row.max_rhat >= row.rhat and row.ess >= row.min_bulk_ess > 0
print('Verified A4a scoring, seven samples, controls and contrasts.')
