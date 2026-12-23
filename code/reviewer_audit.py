import pandas as pd,numpy as np,re,collections
from pathlib import Path
import sys,os
from reproduce import root,out as o,main
if len(sys.argv)==1:
 main('verify')
 raise SystemExit
source=Path(sys.argv[1])
def manuscript(stem):
 path=source/(stem+'.tex')
 return path if path.is_file() else source/(stem+'_2026Corrected.tex')
documents={n:manuscript(n).read_text(encoding='utf-8-sig') for n in ['main','appendix','response']}

stats=collections.defaultdict(set)
for p in o.rglob('*.csv'):
 t=pd.read_csv(p)
 for trip in ['estimate lo hi','mean lo hi','mean lower95 upper95','value lo95 hi95','mean lo95 hi95','A Alo Ahi','C Clo Chi','diff lo hi','delta low high','delta lo hi','r lo hi','difference lo95 hi95','selected_minus_comparator lo95 hi95','estimate lo95 hi95','point lo95 hi95']:
  keys=trip.split()
  if set(keys)<=set(t.columns):
   values=t[keys]
   if p==o/'vt2/results.csv':values=values.loc[t.test!='joint']
   for v in values.values:
    stats[tuple(round(float(x)*1000) for x in v)].add(p.name)
seen=set();ok=0
for file in (manuscript(name) for name in documents):
 for i,s in enumerate(file.read_text(encoding='utf8').splitlines(),1):
  s=s.replace(r'\;', ' ')
  s=re.sub(r'\\(?:CenterCI|red|JLRevision|BlueRevision)|[{}$]',' ',s)
  for m in re.finditer(r'(?<![\d.])(-?\d*\.\d{3})\s*\[\s*(-?\d*\.\d{3}),\s*(-?\d*\.\d{3})\s*\]',s):
   t=tuple(round(float(x)*1000) for x in m.groups())
   if t in stats:ok+=1
   elif t not in seen:print(file.name[:3],i,t);seen.add(t)
print(ok,len(seen))
assert ok and not seen,'Unmatched three-decimal estimates or intervals'
a=documents['appendix']
table=a[a.index('Table A9\\quad'):].split('\\end{tabularx}')[0]
rules=pd.read_csv(o/'focal_rules.csv')
assert len(rules)==50
for row in rules.itertuples():
    group=table.split(row.consequent+' as Consequent Behavior')[1].split('as Consequent Behavior')[0]
    lines=[line for line in group.splitlines() if f'{row.support:,}' in line]
    assert len(lines)==1 and (row.rank==1 or (f'{row.confidence:.4f}' in lines[0] and row.antecedent in lines[0].replace(' ',''))),row
def uncolor(text):
    return re.sub(r'\\textcolor\{red\}\{([^{}]*)\}', r'\1', text)

s=uncolor(documents['main'])
descriptives=uncolor(a).split('Table A2a. ',1)[1].split(r'\end{tabular}',1)[0]
labels=['Engagement','Logged purchase','Purchase incidence','Log gameplay intensity','Agentic indicator','Communal indicator','Agentic score','Communal score','Past login','Fatigue','Past purchase','Multiplayer','Male avatar','Log tenure']
d=pd.read_csv(o/'variables.csv',index_col=0)
assert len(labels)==len(d)
for label,values in zip(labels,d[['mean','std','min','max']].values):
    expected=label+' & '+' & '.join(f'{x:.3f}' if abs(x)>.0005 else '0.000' for x in values)
    assert expected in descriptives,expected
sample_sizes=pd.read_csv(o/'sample_sizes.csv',index_col='sample')
a2=uncolor(a).split('Table A2. ',1)[1].split('Table A2a. ',1)[0]
for key,label in [('players','Players in analysis samples'),('days','Player-days in analysis samples')]:
    counts=[f'{sample_sizes.at[sample,key]:,}' for sample in ('eligible','main','remainder','2018')]
    assert ' & '.join([label]+counts) in a2, (label,counts)
for sample in ('forecast','main and forecast'):
    assert f"{sample_sizes.at[sample,'players']:,}" in a2
evidence=pd.read_csv(o/'observed.csv').set_index(['outcome','score'])
assert evidence.index.is_unique and len(evidence)==6
paragraph=s.split(r'\textbf{Model-free Evidence.}',1)[1].split(r'\textbf{Hierarchical Bayesian Model.}',1)[0]
for outcome,label in [('played','Engagement and continuous score'),('purchase_amount_raw','Spending in RMB and score'),('purchase_log1p','Logged purchase and score')]:
    row=uncolor(a).split(label+' & ',1)[1].split(r'\\',1)[0].split(' & ')
    for j,key in enumerate(('PCA0_7d','PCA1_7d')):
        stat=evidence.loc[(outcome,key)]
        ci=f'[{stat.lo:.3f}, {stat.hi:.3f}]'
        assert f'{stat.r:.3f} {ci}' == row[j].strip(),(outcome,key)
        assert f'$r={stat.r:.3f}$, 95\\% CI $'+ci+'$' in paragraph,(outcome,key)
print('Verified the Table A2 analysis samples and six player-bootstrap intervals in Section 4.4 and Table A17.')
for name,row in pd.read_csv(o/'theory_loadings.csv',index_col=0).iterrows():
    line=next(line for line in s.splitlines() if name+' Seq.' in line)
    assert all(f'{x:.3f}' in line for x in row),name
for name in ['main','response','appendix']:
    for model in ['days7_play','days7_buy']:
        d=pd.read_csv(o/'posterior'/(model+'.csv')).set_index('term').loc['contrast']
        assert f'{d.estimate:.3f} [{d.lo:.3f}, {d.hi:.3f}]' in documents[name]
print('Matched five loading rows, 14 descriptive rows, 50 action baselines/rules and both weekly contrasts in all three documents.')
# H2 and H3 share the engaged-day sample. The amount equation conditions on a purchase.
def posterior(model):
    return pd.read_csv(o/'posterior'/(model+'.csv')).set_index('term')
def interval(row):
    return f'{row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}]'
def numeric_text(doc):
    return uncolor(doc).replace('$','').replace(r'\;', ' ')
docs={name:numeric_text(text) for name,text in documents.items()}
engaged=pd.read_csv(o/'engaged.csv',index_col=0)
n=int(engaged.at['pve_group','count'])
team=round(n*engaged.at['pve_group','mean'])
purchases=round(n*engaged.at['conversion','mean'])
purchase,moderation=posterior('main_buy'),posterior('mod_buy')
for fit in [purchase,moderation,posterior('mod_convert')]:
    assert fit.n.eq(n).all() and fit.players.eq(purchase.players.iloc[0]).all()
assert posterior('mod_amount').n.eq(purchases).all()
for name,text in docs.items():
    assert f'{n:,} play days' in text
    if name!='main':
        assert all(f'{count:,}' in text for count in (team,n-team,purchases))
    for term in ['CM','AM','PCA0_Bi_7d','PCA1_Bi_7d','multi_A','multi_C']:
        assert interval(moderation.loc[term]) in text,(name,term)
for name in ('appendix','response'):
    for label,key in [('Logged purchase','mod_buy'),('Purchase incidence','mod_convert'),
                      ('Log RMB given purchase','mod_amount'),('Prior-week mode, logged purchase','past_mod_buy')]:
        fit=posterior(key)
        expected=' & '.join([label]+[interval(fit.loc[t]) for t in ('AM','CM','interaction')])
        assert expected in docs[name],(name,key)
    for term in ('AM','CM'):
        assert interval(posterior('days7_mod_buy').loc[term]) in docs[name]
print('H2/H3: checked play-day samples, simple slopes, moderation and supplementary contrasts.')
h3=pd.read_csv(o/'h3_selection/contrasts.csv')
for row in h3[(h3.outcome=='y')&h3.contrast.isin(['C','C-A'])].itertuples():
    cell=f'{row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}]'
    assert cell in documents['appendix'] and documents['response'].count(cell)>=2,cell
for term in ('C','A'):
    row=h3[(h3.design=='overlap')&(h3.outcome=='y')&(h3.contrast==term)].iloc[0]
    assert interval(row) in docs['main']
print('H3: all eight selection estimates and intervals verified.')

# Match VT2 by row and column, even when nearby numbers coincide.
v=pd.read_csv(o/'vt2/results.csv').set_index(['case','test'])
def vtcell(c,k):
    x=v.loc[(c,k)]
    return f'{x["mean"]:.3f} [{x.lo:.3f}, {x.hi:.3f}]'
def check_row(doc,label,case,keys):
    matches=[s for s in doc.splitlines() if s.startswith(label+' & ')]
    def parse(s):
        return [cell.replace(r'\;', ' ').replace('$','').replace(r'\CenterCI{','').replace('}{',' ').replace('}','').strip() for cell in s.split(r'\\')[0].split('&')[1:]]
    expected=[vtcell(case,k) if k else '' for k in keys]
    assert any(parse(s)==expected for s in matches),(label,expected,matches)
for name in ['main','response']:
    for label,keys in [('Agentic',['A_eng','A_buy']),('Communal',['C_eng','C_buy']),('Predicted difference',['H1','H2']),(r'Agentic $\times$ multiplayer',['','AM']),(r'Communal $\times$ multiplayer',['','CM']),('Interaction difference',['','CM-AM']),('Intercept',['eng_intercept','buy_intercept']),('Residual SD',['eng_sd','buy_sd'])]:
        check_row(documents[name],label,'theory_wide',keys)
for label,case in [('Table 5','theory_wide'),('Narrower priors','theory'),('2011 prior centers','theory_history'),('Both intentions moderated','wide'),('Quadratic log SD','theory_curve')]:
    check_row(documents['appendix'],label,case,['H1','H2','CM','CM-AM'])
print('VT2: verified Table 5 in the manuscript and response, plus all five A33 moderation rows.')


# Verify the complete table, including the terms omitted in the two base specifications.
def check_table4():
    body=documents['main'].split(r'\label{tab:main-results}',1)[1].split(r'\end{table}',1)[0]
    cases=['base_play','main_play','base_buy','main_buy','mod_buy','main_convert','main_amount']
    labels={
        'AgenticBi':'PCA0_Bi_7d', 'CommunalBi':'PCA1_Bi_7d',
        'Multiplayer':'pve_group',r'AgenticBi $\times$ Multiplayer':'AM',
        r'CommunalBi $\times$ Multiplayer':'CM','Male avatar':'male',
        'Log tenure':'log_tenure','Fatigue':'log_total_num_fatigue_exhausted_7d',
        'PastPurchase':'log_total_num_purchases_7d','PastLogin':'log_total_num_login_7d',
        'Constant':'intercept','Random intercept SD':'player_sd','Residual SD':'error_sd',
        'H1 or H2 contrast':'contrast',
        'WAIC':'waic','Players':'players','Player-days':'n'}
    checked=0
    rows={l.split(' & ')[0]:l.split(r'\\')[0].split(' & ')[1:] for l in body.splitlines() if l.split(' & ')[0] in labels}
    assert set(rows)==set(labels),set(rows)^set(labels)
    for j,model in enumerate(cases):
        post=posterior(model)
        allowed=set(post.index).difference(['multi_A','multi_C','multi_gap','interaction'])
        if model=='mod_buy':allowed.remove('contrast')
        found=set()
        for label,cells in rows.items():
            assert len(cells)==len(cases),label
            term=labels[label]
            s=cells[j].strip()
            if term in ('waic','players','n'):
                assert s==f'{post.iloc[0][term]:,.0f}',(model,label)
            elif term in allowed:
                found.add(term)
                row=post.loc[term]
                levels=[(row.lo90,row.hi90),(row.lo,row.hi),(row.lo99,row.hi99)]
                stars=0 if term.endswith('_sd') else sum(lo>0 or hi<0 for lo,hi in levels)
                assert s.count('*')==stars,(model,label,s)
                nums=re.findall(r'-?\d+\.\d{3}',s)
                assert nums==[f'{v:.3f}' if abs(v)>.0005 else '0.000' for v in (row.estimate,row.lo,row.hi)],(model,label,s)
                checked+=1
            else:
                assert not s,(model,label,s)
        assert found==allowed,(model,found^allowed)
        assert all(label in rows for label in ['WAIC','Players','Player-days'])
    assert checked==70,checked
    print(f'Table 4: {checked} estimates, intervals and stars, plus WAIC and sample sizes in all seven models.')
check_table4()

# Check the broader illustrative rules separately from the rules retained for scoring.
from reproduce import locate
rule_file=locate()/'field_rules.csv'
if rule_file.is_file():
    field=pd.read_csv(rule_file)
    for before,after in [('Trade','FriendMake'),('FriendMake','GuildJoin')]:
        row=field[(field.antecedent==before)&(field.consequent==after)]
        assert len(row)==1 and f'{int(row.sup.iloc[0]):,} sessions' in documents['appendix']
        assert not ((rules.antecedent==before)&(rules.consequent==after)).any()
for target in ['Levelup','AchievementMake']:
    assert rules[(rules.consequent==target)&(rules['rank']==2)].antecedent.item()=='PVE'
counts=rules[rules['rank']==1].set_index('consequent').support
assert counts[['PVE','Levelup','AchievementMake']].min()>counts[['FriendMake','GuildJoin']].max()

# VT1. Reconstruct all archived gaps, then check the full sample reported in Section 5.1.
observed = pd.read_csv(o/'round3/Round3_Validation1_observed.csv').set_index(['group', 'method', 'pair']).sort_index()
averages = pd.read_csv(o/'round3/VT1_average_gap.csv')
assert set(zip(averages['sample'], averages.method)) == {(s, m) for s in ('All', 'MMORPG') for m in ('Spearman', 'Phi')}
assert len(averages) == 4 and observed.index.is_unique
for row in averages.itertuples():
    full = row.sample == 'All'
    cells = observed.loc[('all' if full else 'MMORPG', row.method), :]
    assert (cells.n == row.n).all() and row.n == (414 if full else 244)
    gaps = cells.loc[['Agency gap', 'Communion gap']]
    np.testing.assert_allclose(gaps.value, [cells.value['Agency--Agentic'] - cells.value['Agency--Communal'],
                                           cells.value['Communion--Communal'] - cells.value['Communion--Agentic']], atol=1e-12, rtol=0)
    np.testing.assert_allclose(row.estimate, gaps.value.mean(), atol=1e-12, rtol=0)
    assert row.lo < row.estimate < row.hi and 0 < row.p_two_sided <= 1
    if not full:
        continue
    symbol = r'\rho' if row.method == 'Spearman' else r'\varphi'
    label = ('Spearman' if row.method == 'Spearman' else 'Binary') + ' ($' + symbol + '$)'
    for doc in ('appendix', 'response'):
        lines = documents[doc].splitlines()
        for name, pairs in [('Same', ('Agency--Agentic', 'Communion--Communal')),
                            ('Other', ('Agency--Communal', 'Communion--Agentic'))]:
            line = next(s for s in lines if name+' orientation ($'+symbol+'$)' in s)
            for text, pair in zip(line.split(' & ')[1:], pairs, strict=True):
                val = cells.loc[pair]
                assert f'{val.value:.3f} [{val.lo95:.3f}, {val.hi95:.3f}]' in text, (doc, pair)
        line = next(s for s in lines if s.startswith(label+' & '))
        # The response reproduces only the two average gaps from Appendix Table A23.
        fields = line.split(' & ')
        if doc == 'appendix':
            assert len(fields) == 5
            for text, gap in zip(fields[1:3], gaps.itertuples(), strict=True):
                assert rf'\CenterCI{{{gap.value:.3f}}}{{[{gap.lo95:.3f}, {gap.hi95:.3f}]}}' in text
        else:
            assert len(fields) == 3, (doc, label)
        assert rf'\CenterCI{{{row.estimate:.3f}}}{{[{row.lo:.3f}, {row.hi:.3f}]}} & {row.p_two_sided:.3f}' in line
    for doc in (('main','response') if row.method == 'Spearman' else ('response',)):
        estimate = r'$\Delta'+symbol+f'={row.estimate:.3f}'+r'$, 95\% CI '+f'[{row.lo:.3f}, {row.hi:.3f}]'
        assert any(estimate in s and 'p='+f'{row.p_two_sided:.3f}'[1:] in s for s in documents[doc].splitlines())
        for pair in ('Agency--Agentic', 'Communion--Communal'):
            val = cells.loc[pair]
            assert f'{val.value:.3f} [${val.lo95:.3f}$, {val.hi95:.3f}]' in documents[doc]
support = pd.read_csv(o/'round3/VT1_sequential_match_support.csv').set_index('sample').loc['All']
assert rf"{int(support.at_least_one_sequential_match)} of {int(support.respondents)} episodes ({100*support.share:.1f}\%)" in documents['appendix']
print('VT1: verified four archived gaps, both reported methods, all intervals, permutation p-values and episode coverage.')


# Verify Table A6 by specification and column, including sensitivity samples.
modes=pd.read_csv(o/'mode2018.csv').set_index('model')
def a6cell(model,term):
    v=pd.read_csv(o/'posterior'/(model+'.csv')).set_index('term').loc[term]
    return f'{v.estimate:.3f} [{v.lo:.3f}, {v.hi:.3f}]'
a6=uncolor(documents['appendix']).split('Table A6. ',1)[1].split('A.5 Chronological',1)[0]
for name,label,terms in [
    ('later_play','Engagement',['PCA0_Bi_7d','PCA1_Bi_7d','contrast']),
    ('later_buy','Logged shop value',['PCA0_Bi_7d','PCA1_Bi_7d','contrast']),
    ('later_mod_buy','Team play interaction',['AM','CM','interaction'])]:
    assert ' & '.join([label]+[a6cell(name,t) for t in terms]) in a6,name
for model,row in modes.iterrows():
    if model=='later_mod_buy':
        for term in ('AM','CM'):
            assert a6cell(model,term) in docs['main']
        assert a6cell(model,'interaction') in docs['response']
        assert f'{row.days:,}' in a6 and f'{row.team_days:,}' in a6
        assert f'{row.observed_other_days:,}' in a6 and f'{row.no_event_days:,}' in a6
        continue
    heading='All game rounds' if row.source=='round_team_max' else 'Rounds matched to the stage unlock log'
    part=a6.split(heading,1)[1].split('Rounds matched to the stage unlock log',1)[0]
    label={'all':'All play days','separate':'Separate category','observed':('Recorded rounds only' if row.source=='round_team_max' else 'Recorded stages only')}[row.reference]
    expected=' & '.join([label,f'{row.days:,}']+[a6cell(model,t) for t in ['AM','CM','interaction']])
    assert expected in part,model
for model,term in [('later_mod_buy','AM'),('later_mod_buy','CM'),('later_split_mod_buy','CM'),('later_observed_mod_buy','CM')]:
    assert a6cell(model,term) in documents['response']
print('A6: verified the 2018 slopes, daily team interactions, six sensitivity rows and text references.')

# The manuscript summarizes the holdout. A7 and the response give all scores and intervals.
# Check each column, including A&C added to the data-driven predictors.
forecast = pd.read_csv(o / 'prediction' / 'prediction.csv')
forecast = forecast.loc[forecast.reference.eq('DD')].set_index(['task', 'metric', 'model'])
assert forecast.index.is_unique
models = ['binary', 'continuous', 'DD', 'DD_binary', 'DD_continuous', 'counts']
metrics = [
    ('Engagement AUC', 'engage', 'AUC'),
    ('Engagement Brier score', 'engage', 'Brier'),
    ('Intensity RMSE', 'engagement_intensity', 'RMSE'),
    ('Purchase incidence AUC', 'conversion', 'AUC'),
    ('Logged purchase RMSE', 'purchase', 'RMSE'),
]
def tex_cells(line):
    plain = uncolor(line)
    return [s.strip() for s in plain.split(r'\\', 1)[0].split(' & ')]

def score_cell(task, metric, key):
    row = forecast.loc[(task, metric, key)]
    assert row.score_low <= row.score <= row.score_high, (task, metric, key)
    return r'\ForecastScore{' + f'{row.score:.4f}' + '}{' + f'[{row.score_low:.4f}, {row.score_high:.4f}]' + '}'

for name in ('appendix', 'response'):
    table = documents[name].split(r'\textbf{Table A7.', 1)[1].split(r'\end{minipage}', 1)[0]
    rows = [tex_cells(line) for line in table.splitlines() if ' & ' in line]
    assert len(rows)==len(metrics)+1 and table.count(r'\ForecastScore{')==30, name
    for label, task, metric in metrics:
        expected = [label] + [score_cell(task, metric, key) for key in models]
        assert expected in rows, (name, label, expected)

# Check the numerical claims retained in the main text against the same CSV.
summary = documents['main'].split(r'\textbf{Predictive Power.}',1)[1].split(r'\textbf{Out-of-time validation in 2018.}',1)[0]
summary = re.sub(r'\\deleted\{[^{}]*\}', '', summary)
for task in ('engage','conversion'):
    for key in ('binary','DD'):
        score = forecast.at[(task, 'AUC', key), 'score']
        assert f'{score:.4f}' in summary, (task, key)
    row = forecast.loc[(task,'AUC','binary')]
    for name in (('main','appendix','response') if task=='engage' else ('appendix','response')):
        section = summary if name=='main' else documents[name]
        assert f'{row.delta:.4f}' in section and f'[{row.low:.4f}, {row.high:.4f}]' in section.replace('$',''), (task, name)
assert 'Table~A7' in summary
print('2011 prediction: 30 scores and 95% intervals verified in both A7 copies, plus main-text AUCs and paired comparisons.')
