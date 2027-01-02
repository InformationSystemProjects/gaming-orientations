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
def strip_colors(s):
 # Resolve table references from their order in the manuscript, including xr labels.
 tables = re.findall(r'\\label\{(tab:[^}]+)\}',manuscript('main').read_text(encoding='utf-8-sig'))
 for i,label in enumerate(tables,1):
  s=s.replace(r'\ref{M-'+label+'}',str(i))
 s=re.sub(r'\\(?:[A-Za-z]*Revision(?:New)?|red)\{',lambda _:r'\textcolor{NewPurple}{',s)
 pt=re.compile(r'\\textcolor\{(?:NewPurple|black|red|Corrected)\}\{')
 while m:=pt.search(s):
  n=1;i=m.end()
  while n:
   if s[i] in '{}' and (s[i-1]!='\\' or s[i-2:i]=='\\\\'):n+=1 if s[i]=='{' else -1
   i+=1
  s=s[:m.start()]+s[m.end():i-1]+s[i:]
 return s
documents={n:strip_colors(manuscript(n).read_text(encoding='utf-8-sig')) for n in ['main','appendix','response']}

stats=collections.defaultdict(set)
for p in o.rglob('*.csv'):
 t=pd.read_csv(p)
 if p==o/'checks/full_survey.csv':t=t.rename(columns={'contrast':'estimate'})
 for trip in ['estimate lo hi','mean lo hi','mean lower95 upper95','value lo95 hi95','mean lo95 hi95','A Alo Ahi','C Clo Chi','diff lo hi','delta low high','delta lo hi','r lo hi','difference lo95 hi95','selected_minus_comparator lo95 hi95','estimate lo95 hi95','point lo95 hi95','score score_low score_high','mse mse_low mse_high','auc auc_low auc_high']:
  keys=trip.split()
  if set(keys)<=set(t.columns):
   values=t[keys]
   if p==o/'vt2/results.csv':values=values.loc[t.test!='joint']
   for v in values.values:
    stats[tuple(round(float(x)*1000) for x in v)].add(p.name)
# Refit avatar contrasts in memory for the response and Table A16
# when checking the author-supplied sources, leaving the public outputs unchanged.
from reproduce import locate
os.environ['GAMING_DATA']=str(locate())
sys.path.insert(0,str(root/'tasks'))
from field_checks import slope_draws,read
saved_avatar=pd.read_csv(o/'checks/avatar.csv').set_index(['outcome','term'],verify_integrity=True)
male_share=read('players').male.mean()
for key in ('main','response'):
    assert f'{100*male_share:.1f}'+r'\% of the sample' in documents[key]
assert '9,990' in documents['appendix'] and '9,990' in documents['response']
panel=read('panel')
avatar={}
for outcome in ['play','buy']:
    _,female,_,draws,n=slope_draws(panel,outcome,'avatar')
    for term, vector in [('female_C',female),('male_C',female+draws),('male_minus_female_C',draws)]:
        row=saved_avatar.loc[(outcome,term)]
        assert row.n==n
        np.testing.assert_allclose([row.estimate,row.lo,row.hi], [vector.mean(),*np.quantile(vector,[.025,.975])], atol=1e-6)
    av=(draws.mean(),*np.quantile(draws,[.025,.975]))
    stats[tuple(round(float(x)*1000) for x in av)].add('avatar_'+outcome)
    avatar[outcome]=f'{av[0]:.3f} [{av[1]:.3f}, {av[2]:.3f}]'
for key in ['appendix','response']:
    text=documents[key].replace('$','')
    assert 'male relative to female avatars' in text and 'stronger for female avatars' in text, key
    assert saved_avatar.loc[('play','male_minus_female_C'),'hi'] < 0
    assert saved_avatar.loc[('play','male_C'),'lo'] > 0
    buy=saved_avatar.loc[('buy','male_minus_female_C')]
    assert buy.lo < 0 < buy.hi
    for outcome,description in [('play','engagement'),('buy','logged purchase')]:
        phrase=avatar[outcome]+' for '+description
        assert text.count(phrase)>=(2 if key=='response' else 1), (key,phrase)
seen=set();ok=0
for file in (manuscript(name) for name in documents):
 for i,s in enumerate(strip_colors(file.read_text(encoding='utf-8-sig')).splitlines(),1):
  s=re.sub(r'\^\{\*+\}', '', s.replace(r'\;', ' ').replace('$',''))
  s=re.sub(r'\\(?:CenterCI|red|[A-Za-z]*Revision(?:New)?)|[{}$]',' ',s)
  for m in re.finditer(r'(?<![\d.])(-?\d*\.\d{3})\s*\[\s*(-?\d*\.\d{3}),\s*(-?\d*\.\d{3})\s*\]',s):
   t=tuple(round(float(x)*1000) for x in m.groups())
   if t in stats:ok+=1
   elif t not in seen:print(file.name[:3],i,t);seen.add(t)
print(ok,len(seen))
assert ok and not seen,'Unmatched three-decimal estimates or intervals'
print('Verified Communal slope differences (male minus female) in A16 and both replies.')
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
labels=['Engagement','Logged purchase','Purchase likelihood','Log gameplay intensity','Agentic indicator','Communal indicator','Agentic score','Communal score','PastLogin','Fatigue','PastPurchase','Multiplayer','Male avatar','Log tenure']
d=pd.read_csv(o/'variables.csv',index_col=0)
assert len(labels)==len(d)
assert len([i for i in descriptives.splitlines() if ' & ' in i])==13
for label,values in zip(labels,d[['mean','std','min','max']].values):
    expected=label+' & '+' & '.join(f'{x:.3f}' if abs(x)>.0005 else '0.000' for x in values)
    if label in ('Agentic score','Communal score'):
        assert expected not in descriptives
    else:
        assert expected in descriptives,expected
sample_sizes=pd.read_csv(o/'sample_sizes.csv',index_col='sample')
a2=uncolor(a).split('Table A2. ',1)[1].split('Table A2a. ',1)[0]
# Table A2 reports the linked frame and the two overlapping 2011 samples.
for sample,label,period in [
    ('eligible','2011 sampling frame','January 17--31, 2011'),
    ('main','2011 main analysis','January 17--31, 2011'),
    ('forecast','2011 prediction','January 17--31, 2011'),
    ('2018','2018 out-of-time validation','September 28--November 29, 2018'),
]:
    counts=[f'{sample_sizes.at[sample,key]:,}' for key in ('players','days')]
    assert ' & '.join([label,period]+counts) in a2, (label,period,counts)
overlap=sample_sizes.at['main and forecast','players']
assert f'shared {overlap:,} players with the main sample' in a2
evidence=pd.read_csv(o/'observed.csv').set_index(['outcome','score'])
assert evidence.index.is_unique and len(evidence)==6
paragraph=s.split(r'\textbf{Model-free Evidence.}',1)[1].split(r'\textbf{Hierarchical Bayesian Model.}',1)[0].strip()
assert 'Table~A17' in paragraph and len(re.findall(r'\.(?:\s|$)',paragraph))==2
field_text=a.split(r'\textbf{Model-free evidence for H1--H3.}',1)[1].split(r'\begin{minipage}',1)[0]
for outcome,label in [('played','Engagement and indicator'),('purchase_amount_raw','Spending in RMB and indicator'),('purchase_log1p','Logged purchase and indicator')]:
    row=uncolor(a).split(label+' & ',1)[1].split(r'\\',1)[0].split(' & ')
    for j,key in enumerate(('PCA0_Bi_7d','PCA1_Bi_7d')):
        stat=evidence.loc[(outcome,key)]
        ci=f'[{stat.lo:.3f}, {stat.hi:.3f}]'
        assert f'{stat.r:.3f} {ci}' == row[j].strip(),(outcome,key)
        assert f'$r={stat.r:.3f}$' in field_text,(outcome,key)
a1 = a.split('Table A1. ',1)[1].split(r'\end{tabular}',1)[0]
for i,lbl in enumerate(['Agentic indicator','Communal indicator']):
    key=f'PCA{i}_Bi_7d'
    full=pd.read_csv(o/'correlations.csv',index_col=0)
    engaged=pd.read_csv(o/'engaged_correlations.csv',index_col=0)
    assert ' & '.join([lbl]+[f'{a:.3f}' for a in (full.at['played',key],engaged.at['purchase_log1p',key],engaged.at['conversion',key])]) in a1
    if i==1:
        for outcome in ('purchase_amount_raw','purchase_log1p'):
            st=evidence.loc[(outcome,key)]
            assert f'{st.r:.3f} [{st.lo:.3f}, {st.hi:.3f}]' in documents['response'].split(r'\label{r3.1}',1)[1].split(r'\subsection*',1)[0]
ae2=documents['response'].split(r'\label{ae.2}',1)[1].split(r'\subsection*',1)[0]
for measure in ('purchase_amount_raw','purchase_log1p'):
    assert f"r={evidence.at[(measure,'PCA1_Bi_7d'),'r']:.3f}" in ae2
mode_stats=pd.read_csv(o/'observed_by_mode.csv').set_index('contrast',verify_integrity=True)
a17_field=uncolor(a).split('Table A17. ',1)[1].split(r'\end{tabular}',1)[0]
def mode_cell(k):
    row=mode_stats.loc[k]
    return f'{row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}]'
for tag,label in [('other','Other play days'),('team','Multiplayer days'),('change','Multiplayer minus other play days')]:
    assert ' & '.join([label,mode_cell('A_'+tag),mode_cell('C_'+tag)]) in a17_field
z=mode_stats.loc['C_minus_A_change']
assert f'{z.estimate:.3f} (95\\% CI [{z.lo:.3f}, {z.hi:.3f}])' in field_text
assert f"({mode_stats.at['C_team','estimate']:.3f} versus {mode_stats.at['C_other','estimate']:.3f})" in field_text
print('Verified A2, six field correlations and seven paired play-context comparisons in A17.')
for name,row in pd.read_csv(o/'theory_loadings.csv',index_col=0).iterrows():
    line=next(line for line in s.splitlines() if name+' Seq.' in line)
    assert all(f'{x:.3f}' in line for x in row),name
weekly = pd.read_csv(o/'checks/recent_play.csv').query("panel == 'A'").set_index(['model','term'])
for model,label in [('days7_play','Engagement'),('days7_buy','Logged purchase')]:
    cells=[label]
    for key in ['PCA0_Bi_7d','PCA1_Bi_7d','contrast']:
        d=weekly.loc[(model,key)]
        cells.append(f'{d.estimate:.3f} [{d.lo:.3f}, {d.hi:.3f}]')
    assert ' & '.join(cells) in documents['response'],cells
print('Matched five loading rows, 12 descriptive rows, 50 action baselines/rules and both weekly contrasts in the appendix and response.')
# H2 and H3 share the engaged-day sample. The amount equation conditions on a purchase.
def posterior(model):
    return pd.read_csv(o/'posterior'/(model+'.csv')).set_index('term')
def interval(row):
    return f'{row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}]'
def numeric_text(doc):
    return uncolor(doc).replace('$','').replace(r'\;', ' ')
docs={name:numeric_text(text) for name,text in documents.items()}

# Section 4.7 summarizes directions. Check the underlying contrasts in the appendix.
summary = docs['main'].split(r'\label{sec:robustness}',1)[1].split(r'\subsection',1)[0]
assert 'Table A0a. Study design and measures' in docs['appendix']
assert 'tab:overview' not in docs['main']
for label,models in [('A3',['event_play','event_buy']),('A4',['main_intensity']),
                     ('A14, continued',['replace_play','replace_buy'])]:
    assert '~'+label.split(',')[0] in summary
    exhibit = docs['appendix'].split('Table '+label+'.',1)[1].split('Table A',1)[0]
    for model in models:
        row = posterior(model).loc['contrast']
        assert row.lo>0 and interval(row) in exhibit, model
window = pd.read_csv(o/'window.csv').pivot(index='days',columns='H',values='diff')
assert window.index.tolist()==list(range(1,11))
assert window.index[window[1]>0].tolist()==list(range(1,9)) and (window[2]>0).all()
week = pd.read_csv(o/'stability.csv').query('horizon==7').set_index('term')
assert week.at['C','persistence']>week.at['A','persistence']
assert 'every window' in summary and (window[3]>0).all()
detail = documents['appendix'].split('A.3 Robustness studies',1)[1].split('Table A4.',1)[0].replace('$','')
for term in ['A','C','Both']:
    result=week.loc[term]
    assert f'{result.persistence*100:.1f}\\%' in detail
    assert f'[{result.lo*100:.1f}, {result.hi*100:.1f}]' in detail
for h in [7,8,9,10]:
    assert f'{window.loc[h,1]:.3f}' in detail
    if h>8:
        v=pd.read_csv(o/'window.csv').query('days==@h and H==1').iloc[0]
        assert f'[{v.lo:.3f}, {v.hi:.3f}]' in detail
assert all(key in summary for key in ['fig:window','fig:stability','~A18b','~A18c'])
selection = pd.read_csv(o/'selection.csv').set_index('test').loc['selection_C-A']
a18c = docs['appendix'].split('Table A18c.',1)[1].split('Table A',1)[0]
assert selection.lo>0 and interval(selection).replace(' [',' & [') in a18c
print('Checked measurement, event, window, stability and purchase selection results for Section 4.7.')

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
    for label,key in [('Logged purchase','mod_buy'),('Purchase likelihood','mod_convert'),
                      ('Log purchase amount among buyers','mod_amount'),('Prior-week mode, logged purchase','past_mod_buy')]:
        fit=posterior(key)
        expected=' & '.join([label]+[interval(fit.loc[t]) for t in ('AM','CM','interaction')])
        assert expected in docs[name],(name,key)
    panel_c=weekly.loc['days7_mod_buy']
    for key,terms in [('Other play days',['PCA0_Bi_7d','PCA1_Bi_7d','contrast']),('Multiplayer days',['multi_A','multi_C','multi_gap'])]:
        row = ' & '.join([key]+[interval(panel_c.loc[term]) for term in terms])
        assert row in docs[name],(name,row)
print('H2/H3: checked play-day samples, simple slopes, moderation and supplementary contrasts.')
h3=pd.read_csv(o/'h3_selection/contrasts.csv')
for row in h3[(h3.outcome=='y')&h3.contrast.isin(['C','C-A'])].itertuples():
    cell=f'{row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}]'
    assert cell in documents['appendix'] and documents['response'].count(cell)>=2,cell
for term in ('C','A'):
    row=h3[(h3.design=='overlap')&(h3.outcome=='y')&(h3.contrast==term)].iloc[0]
    assert interval(row) in docs['appendix']
team_slopes=h3[(h3.outcome=='y') & (h3.contrast=='C')]
assert len(team_slopes)==4 and (team_slopes.lo>0).all()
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
a33=[('Table~3','theory_wide'),('2011 prior centers','theory_history'),('Both intentions moderated','wide'),('Quadratic log SD','theory_curve')]
assert set(v.index.get_level_values('case'))=={case for _,case in a33}
for name in ['appendix','response']:
    panel=documents[name].split('Table A33. Validation Test 2.',1)[1].split(r'\end{tabularx}',1)[0]
    labels=[line.split(' & ',1)[0] for line in panel.splitlines() if r'\CenterCI{' in line]
    assert labels==[label for label,_ in a33],(name,labels)
    for label,case in a33:
        check_row(panel,label,case,['H1','H2','CM','CM-AM'])
print(f'VT2: verified Table 3 in the manuscript and response, plus all {len(a33)} A33 moderation rows in the appendix and response.')


# Verify the complete table, including the terms omitted in the two base specifications.
def check_table2():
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
    print(f'Table 2: {checked} estimates, intervals and stars, plus WAIC and sample sizes in all seven models.')
check_table2()

def check_table_a14():
    body = documents['appendix'].split('Table A14.',1)[1].split(r'\end{AppendixExhibit}',1)[0]
    fits = pd.read_csv(o/'checks/recent_play.csv')
    columns = ['days7_play','days7_buy','days7_mod_buy','days7_convert','days7_amount']
    labels = {'AgenticBi':'PCA0_Bi_7d','CommunalBi':'PCA1_Bi_7d','Multiplayer':'pve_group',
              r'AgenticBi $\times$ Multiplayer':'AM',r'CommunalBi $\times$ Multiplayer':'CM',
              'PastEngagement':'past_engagement_7d','H1 or H2 contrast':'contrast',
              'Interaction difference':'interaction','Players':'players','Player-days':'n'}
    from reproduce import locate
    d = pd.read_csv(locate()/'panel.csv',dtype={'characterid':str})
    checked = 0
    for panel in ['A','B']:
        block = body.split('Panel '+panel+'.',1)[1].split('Panel ',1)[0]
        rows = {line.split(' & ')[0]:line.split(r'\\')[0].split(' & ')[1:] for line in block.splitlines() if line.split(' & ')[0] in labels}
        assert set(rows)==set(labels)
        for j,model in enumerate(columns):
            f = fits[(fits.panel==panel)&(fits.model==model)].set_index('term')
            sample = d if panel=='A' else d[d.past_engagement_7d.gt(0)]
            if j: sample = sample[sample.played.eq(1)]
            if j==4: sample = sample[sample.conversion.eq(1)]
            assert len(f) and f.index.is_unique and f.n.eq(len(sample)).all() and f.players.eq(sample.characterid.nunique()).all()
            for label,term in labels.items():
                assert len(rows[label])==5
                cell = rows[label][j].strip()
                if term in ('n','players'):
                    assert cell==f'{f.iloc[0][term]:,.0f}',(panel,model,label,cell)
                elif term not in f.index or (term=='contrast' and j==2):
                    assert not cell,(panel,model,label)
                else:
                    r = f.loc[term]
                    stars = sum(a>0 or b<0 for a,b in [(r.lo90,r.hi90),(r.lo,r.hi),(r.lo99,r.hi99)])
                    assert cell.count('*')==stars,(panel,model,label,cell)
                    assert re.findall(r'-?\d+\.\d{3}',cell)==[f'{x:.3f}' if abs(x)>=.0005 else '0.000' for x in (r.estimate,r.lo,r.hi)],(panel,model,cell)
                    checked += 1
            result = interval(f.loc['interaction' if j==2 else 'contrast'])
            assert f.at['interaction' if j==2 else 'contrast','lo']>0, (panel,model)
            if j==2:
                assert f.at['CM','lo']>0, panel
            if j==0:
                assert result in docs['main'].split(r'\textbf{Recent play and active players.}',1)[1].split(r'\subsection',1)[0]
            if panel=='B' and j!=2:
                assert result in docs['response']
    assert checked==46,checked
    print(f'Table A14: verified all {checked} estimates, intervals and stars and ten model samples.')
check_table_a14()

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
# Equation (11) is reproduced in SE.2. A17 contains the full correlation
# matrix, and AE.2 reproduces the average gaps and tests from A23.
def reply_to(label):
    block=documents['response'].split(r'\label{'+label+'}',1)[1].split(r'\subsection*',1)[0]
    return block.split(r'\AR ',1)[1]

se2=reply_to('se.2')
ae2=reply_to('ae.2')
r2_8=reply_to('r2.8')
r1_5=reply_to('r1.5')
main_gap=documents['main'].split(r'\label{eq:vt1-average-gap}',1)[0].rsplit(r'\begin{equation}',1)[1]
reply_gap=se2.split(r'\tag{',1)[0].rsplit(r'\[',1)[1]
equation=(r'\Delta\rho=\frac{1}{2}\Bigl['
          r'\underbrace{(\rho_{AA}-\rho_{AC})}_{\text{Agency gap}}+'
          r'\underbrace{(\rho_{CC}-\rho_{CA})}_{\text{Communion gap}}\Bigr].')
for location,expr in [('Section 5.1',main_gap),('SE.2',reply_gap)]:
    assert ''.join(expr.split())==''.join(equation.split()), (location,'average gap formula')
assert 'Table~A17' in se2 and 'Table~A23' in se2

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
    for name, pairs in [('Same', ('Agency--Agentic', 'Communion--Communal')),
                        ('Other', ('Agency--Communal', 'Communion--Agentic'))]:
        prefix=name+' orientation ($'+symbol+'$) & '
        lines=[line for line in uncolor(documents['appendix']).splitlines() if line.startswith(prefix)]
        assert len(lines)==1,('A17',prefix)
        for text,pair in zip(lines[0].split(' & ')[1:],pairs,strict=True):
            val=cells.loc[pair]
            assert f'{val.value:.3f} [{val.lo95:.3f}, {val.hi95:.3f}]' in text,('A17',pair)
    for doc,body in [('appendix',documents['appendix']),('response',ae2)]:
        lines=body.splitlines()
        line = next(s for s in lines if s.startswith(label+' & '))
        # Both copies also report the two orientation-specific gaps.
        fields = line.split(' & ')
        assert len(fields) == 5
        for text, gap in zip(fields[1:3], gaps.itertuples(), strict=True):
            assert rf'\CenterCI{{{gap.value:.3f}}}{{[{gap.lo95:.3f}, {gap.hi95:.3f}]}}' in text
        assert rf'\CenterCI{{{row.estimate:.3f}}}{{[{row.lo:.3f}, {row.hi:.3f}]}} & {row.p_two_sided:.3f}' in line
    point=r'$\Delta'+symbol+f'={row.estimate:.3f}'+r'$'
    estimate=point+rf', 95\% CI [{row.lo:.3f}, {row.hi:.3f}]'
    # SE.2, R1.5 and R2.8 report the full scores only. AE.2 and Table A23 also give the binary gap.
    if row.method=='Spearman':
        for location,body in [('SE.2',se2),('R2.8',r2_8)]:
            assert estimate in body,(location,estimate)
    if row.method=='Spearman':assert point in r1_5,('R1.5',point)
    if row.method=='Spearman':
        assert any(estimate in line and 'p='+f'{row.p_two_sided:.3f}'[1:] in line
                   for line in documents['main'].splitlines())
        for pair in ('Agency--Agentic', 'Communion--Communal'):
            val = cells.loc[pair]
            assert f'{val.value:.3f} [${val.lo95:.3f}$, {val.hi95:.3f}]' in documents['main']
support = pd.read_csv(o/'round3/VT1_sequential_match_support.csv').set_index('sample').loc['All']
assert rf"{int(support.at_least_one_sequential_match)} of {int(support.respondents)} episodes ({100*support.share:.1f}\%)" in documents['appendix']
print('VT1: verified Equation (11), A17 correlations, A23 gaps, intervals, permutation p-values, response summaries and episode coverage.')


# Verify Table A6 by specification and column, including sensitivity samples.
modes=pd.read_csv(o/'mode2018.csv').set_index('model')
def a6cell(model,term):
    v=pd.read_csv(o/'posterior'/(model+'.csv')).set_index('term').loc[term]
    return f'{v.estimate:.3f} [{v.lo:.3f}, {v.hi:.3f}]'
a6=uncolor(documents['appendix']).split('Table A6. ',1)[1].split('A.5 Out-of-sample',1)[0]
for name,label,terms in [
    ('later_play','Engagement',['PCA0_Bi_7d','PCA1_Bi_7d','contrast']),
    ('later_buy','Logged shop value',['PCA0_Bi_7d','PCA1_Bi_7d','contrast']),
    ('later_mod_buy','Team play interaction',['AM','CM','interaction'])]:
    assert ' & '.join([label]+[a6cell(name,t) for t in terms]) in a6,name
for model,row in modes.iterrows():
    if model=='later_mod_buy':
        for term in ('AM','CM'):
            assert a6cell(model,term) in a6 and a6cell(model,term) in docs['response']
        assert a6cell(model,'interaction') in docs['response']
        assert f'{row.days:,}' in a6 and f'{row.team_days:,}' in a6
        assert f'{row.observed_other_days:,}' in a6 and f'{row.no_event_days:,}' in a6
    assert row.source == 'round_team_max'
    part=a6.split('Table A6, continued.',1)[1]
    label={'all':'All play days','separate':'Separate category','observed':'Recorded rounds only'}[row.reference]
    expected=' & '.join([label,f'{row.days:,}']+[a6cell(model,t) for t in ['AM','CM','interaction']])
    assert expected in part,model
for model,term in [('later_mod_buy','AM'),('later_mod_buy','CM'),('later_split_mod_buy','CM'),('later_observed_mod_buy','CM')]:
    assert a6cell(model,term) in documents['response']
print('A6: verified the 2018 slopes, daily team interactions, three sensitivity rows and text references.')

# A7 and A8 compare A&C with the data-driven PCA benchmark.
forecast = pd.read_csv(o / 'prediction' / 'prediction.csv')
primary = ['binary', 'DD']
assert forecast.reference.eq('DD').all()
assert set(forecast.model) == set(primary)
# The raw action counts are reported separately in the robustness discussion.
activity = pd.read_csv(o / 'prediction' / 'raw_counts.csv').set_index(['year', 'task', 'metric', 'model'], verify_integrity=True)
nine = activity.xs('counts', level='model')
forecast = forecast.set_index(['task', 'metric', 'model'])
assert forecast.index.is_unique
titles = [r'A\&C', 'Data-driven benchmark']
metrics = [
    ('Engagement AUC', 'engage', 'AUC'),
    ('Engagement Brier score', 'engage', 'Brier'),
    ('Purchase likelihood AUC', 'conversion', 'AUC'),
    ('Logged purchase RMSE', 'purchase', 'RMSE'),
    ('Gameplay intensity RMSE', 'engagement_intensity', 'RMSE'),
]
def tex_cells(line):
    plain = uncolor(line)
    return [s.strip() for s in plain.split(r'\\', 1)[0].split(' & ')]

def score_cell(task, metric, key):
    row = forecast.loc[(task, metric, key)]
    assert row.score_low <= row.score <= row.score_high, (task, metric, key)
    return r'\ForecastScore{' + f'{row.score:.4f}' + '}{' + f'[{row.score_low:.4f}, {row.score_high:.4f}]' + '}'

def prediction_table(number, copies):
    marker = r'\textbf{Table ' + number + '.'
    def tables(name):
        return [s.split(r'\begin{tabularx}', 1)[1].split(r'\end{tabularx}', 1)[0]
                for s in documents[name].split(marker)[1:]]
    appendix, response = tables('appendix'), tables('response')
    assert len(appendix) == 1 and len(response) == copies, number
    assert all(table == appendix[0] for table in response), number
    rows = [tex_cells(line) for line in appendix[0].splitlines() if ' & ' in line]
    assert all(cell.endswith(title) for cell, title in zip(rows[0][1:3], titles, strict=True)), number
    return rows

rows = prediction_table('A7', 1)
assert len(rows[0]) == 3 and rows[0][0].endswith('Outcome and metric')
for row, (label, task, metric) in zip(rows[1:], metrics, strict=True):
    assert row == [label] + [score_cell(task, metric, key) for key in primary], row
for number, designs in [('A7e', 2), ('A7f', 6)]:
    rows = prediction_table(number, 1)
    assert len(rows) == designs + 1 and all(len(row) == 4 for row in rows), number
    assert rows[0][-1].endswith(r'Difference [95\% CI]'), number

# Keep measurement details with the models and verify the three prediction summaries.
main_text=documents['main']
assert all(k in main_text for k in (r'\ln(1+S_{it})',r'\ln(S_{it})','Single-equation purchase model','Two-part purchase model'))
body=main_text.split(r'\label{sec:generalizability}',1)[1].split(r'\section{',1)[0].strip()
parts=re.split(r'\n\s*\n',body)
assert len(parts)==3 and all(p.startswith(r'\textbf{') for p in parts)
assert all(term in parts[1] for term in ('1,170','2018 mean cutoffs','2011 cutoffs and coefficients fixed','~A6','~A8','about 5\\%'))
assert all(term in parts[2] for term in ('full week','previous day','~A7e','~A7f'))
# Check the numerical claims retained in the main text against the same CSV.
summary = documents['main'].split(r'\textbf{Prediction in the 2011 holdout.}',1)[1].split(r'\textbf{Out-of-time validation in 2018.}',1)[0]
summary = re.sub(r'\\deleted\{[^{}]*\}', '', summary)
for task in ('engage','conversion'):
    for key in ('binary','DD'):
        score = forecast.at[(task, 'AUC', key), 'score']
        assert f'{score:.4f}' in summary, (task, key)
    row = forecast.loc[(task,'AUC','binary')]
    for name in ('main','appendix','response'):
        section = summary if name=='main' else documents[name]
        # The text reports AUC differences in percentage points.
        section = section.replace('$','')
        assert f'{100*row.delta:.2f} percentage points' in section, (task, name)
        assert f'[{100*row.low:.2f}, {100*row.high:.2f}]' in section, (task, name)
assert 'Table~A7' in summary
for name,doc in documents.items():
    authored='\n'.join(line for line in doc.splitlines() if not line.startswith(r'\RC'))
    assert not re.search(r'\bbenchmarks\b|\b(?:first|second|either) benchmark\b',authored,re.I), name
    assert 'data-driven benchmark' in authored
print('Verified A7 and the matching response tables for A7, A7e and A7f.')

# Compare the two Bayesian purchase specifications on a common holdout target.
# Section A.5 reports the reduction in error, reversing the CSV sign.
a5=documents['appendix'].split('We compare both Bayesian purchase models',1)[1].split(r'\par',1)[0]
paired=pd.read_csv(o/'prediction/purchase_models/bayesian_rmse.csv').set_index('comparison')
assert paired.index.is_unique and (paired.play_days==24104).all() and (paired.players==8678).all()
one,two,gap=paired.loc[['one_part','two_part','one_minus_two'],'RMSE_or_difference']
diff=paired.loc['one_minus_two']
assert np.isclose(one-two,gap) and diff.lo95 < gap < diff.hi95 < 0
assert f'({one:.4f} versus {two:.4f}, reduction {-gap:.4f} [{-diff.hi95:.4f}, {-diff.lo95:.4f}])' in a5
print('Verified the separate Bayesian holdout comparison and the paired player bootstrap interval.')

# Match complete rows, including all six A7f designs.
checks = o/'checks'
def section(start):
    return documents['appendix'].split(start,1)[1].split(r'\end{minipage}',1)[0].replace('$','').replace(r'\,',' ')

def ci(row, places=3, field='estimate'):
    return f'{getattr(row,field):.{places}f} [{row.lo:.{places}f}, {row.hi:.{places}f}]'

# Check denominators in A.1 and A17 and both sets of item coefficients in A33.
shares = pd.read_csv(o/'indicator_shares.csv').set_index('measure', verify_integrity=True)
def share_text(key):
    row = shares.loc[key]
    return f"{int(row['count']):,} of {int(row.total):,} play days ({row.share:.2%})".replace('%',r'\%')

joint = share_text('both_above_mean').replace('of ', 'of the ').replace('play days', 'player-days')
assert joint in section('Orientation indicators.')
for key in ['purchase_high_communal', 'purchase_other']:
    assert share_text(key) in section('Model-free evidence for H1--H3.')
    assert share_text(key) in reply_to('r3.1')
pref = pd.read_csv(o/'supplement.csv').query("source=='preference'").set_index('controls', verify_integrity=True)
assert set(pref.index) == {False, True}
for adjusted, label in [(False,'base'), (True,'adjusted')]:
    row = pref.loc[adjusted]
    a = f'{row.A:.3f} [{row.Alo:.3f}, {row.Ahi:.3f}]'
    c = f'{row.C:.3f} [{row.Clo:.3f}, {row.Chi:.3f}]'
    expected = ' & '.join([f'Item preference ({label})', a, c, f"{row['diff']:.3f} [{row.lo:.3f}, {row.hi:.3f}]"])
    assert expected in section('Table A33 (continued).') and expected in reply_to('ae.3')
    assert np.isclose(row.C - row.A, row['diff'])
assert r'\hyperref[ae.3]' in reply_to('r3.3') and 'Table~A33' in reply_to('r3.3')

hist = pd.read_csv(checks/'history_auc.csv').set_index(['design','model'])
assert hist.index.is_unique and len(hist)==6 and set(hist.index.get_level_values('model'))=={'binary'}
lines = [line for line in section('Table A7f.').splitlines() if line.startswith(('As in Table','History as in','Common start','Full week'))]
for design,line in zip(['A7','aligned','complete','A7_archive','aligned_archive','complete_archive'],lines,strict=True):
    t = hist.loc[(design,'binary')]
    assert 0 < t.low < t.delta < t.high and np.isclose(t.score - t.benchmark, t.delta)
    assert tex_cells(line)[1:] == [f'{t.score:.4f}', f'{t.benchmark:.4f}',
                                    f'{t.delta:.4f} [{t.low:.4f}, {t.high:.4f}]'], design

pdir=o/'prediction'
purchase=pd.read_csv(pdir/'transfer_conversion.csv').set_index(['mode','representation'])
diffs=pd.read_csv(pdir/'transfer_paired_conversion.csv').set_index(['mode','metric','representation','comparator'])
dd='DD-PCA-2'
frozen=pd.read_csv(pdir/'transfer_frozen.csv').set_index(['task','model'])
transfer_cells = {}
for k,rep in [('binary','A/C'),('DD',dd)]:
    play=frozen.loc[('engage',k)]
    cells=[]
    for row,key in [(play,'score'),(play,'mse'),(purchase.loc[('frozen',rep)],'auc'),(frozen.loc[('purchase',k)],'score')]:
        point,lo,hi=row[key],row[key+'_low'],row[key+'_high']
        assert lo < point < hi, (k,key)
        cells.append(r'\ForecastScore{'+f'{point:.4f}'+'}{'+f'[{lo:.4f}, {hi:.4f}]'+'}')
    label=r'A\&C' if k=='binary' else 'Data-driven benchmark'
    transfer_cells[k] = cells
    phrase=f'{play.score:.4f} (95\\% CI [{play.score_low:.4f}, {play.score_high:.4f}]) for '
    phrase+=(label if k=='binary' else 'the data-driven benchmark')
    assert phrase in documents['appendix'] and documents['response'].count(phrase)==2,phrase
rows = prediction_table('A8', 2)
labels = [m[0] for m in metrics[:3]] + ['Logged shop value RMSE']
assert len(rows[0]) == 3 and rows[0][0].endswith('Outcome and metric')
for i, (row, label) in enumerate(zip(rows[1:], labels, strict=True)):
    assert row == [label] + [transfer_cells[key][i] for key in primary], row
# Differences are A&C minus the activity counts, in percentage points for AUC.
def gap9(year,task,metric):
    v=nine.loc[(year,task,metric)]
    k,f=(100,'.2f') if metric=='AUC' else (1,'.4f')
    return f'{k*v.ac_minus:{f}}'+(' percentage points' if metric=='AUC' else '')+f' [{k*v.ac_minus_low:{f}}, {k*v.ac_minus_high:{f}}]'
paragraph = documents['appendix'].split('Robustness to using raw action counts.', 1)[1].split(r'\par', 1)[0].replace('$','')
reply = reply_to('se.1')
assert all(s in paragraph for s in [r'\ln(1+x)', 'nine major actions', 'preceding seven days', 'regardless of order'])
assert all(s in parts[2] for s in ['log-transformed weekly counts of all nine major actions', 'within one percentage point'])
assert all(s in reply for s in ['all nine major actions', 'five focal actions', 'ignores their order',
                                'preceding week', 'less than one percentage point'])
for year in (2011, 2018):
    for task in ('engage', 'conversion'):
        gap = gap9(year, task, 'AUC')
        assert gap in paragraph, (year, task, gap)
        if task == 'engage':
            assert nine.at[(year, task, 'AUC'), 'ac_minus_low'] > 0
            assert gap.replace(' [', r' (95\% CI [') + ')' in reply, gap
        else:
            assert abs(nine.at[(year, task, 'AUC'), 'ac_minus']) < .01
assert gap9(2018, 'engage', 'Brier') in paragraph
for model in ('counts','binary'):
    assert f"{activity.at[(2011,'engagement_intensity','RMSE',model),'score']:.4f}" in paragraph
for name, document in documents.items():
    for table in re.findall(r'\\begin\{(tabularx?|longtable|tabular\*)\}(.*?)\\end\{\1\}', document, re.S):
        assert not re.search(r'raw (?:action |activity )?counts|log-transformed (?:activity |action )?counts', table[1], re.I), name
print('Verified the nine-action robustness checks in Section 4.8, Appendix A.5 and SE.1.')
eng=frozen.loc[('engage','binary')]
assert np.isclose(eng.score-frozen.at[('engage','DD'),'score'],eng.delta)
purchase_gap=diffs.loc[('frozen','AUC','A/C',dd)]
for point,lo,hi in [(eng.delta,eng.lo,eng.hi),(purchase_gap.difference,purchase_gap.lo95,purchase_gap.hi95)]:
    phrase=f'{100*point:.2f} percentage points (95\\% CI [{100*lo:.2f}, {100*hi:.2f}])'
    assert -0.01 < point < 0 and hi < 0
    for doc in ('appendix','response'):
        assert phrase in documents[doc].replace('$',''),(doc,phrase)
for doc in documents:
    text=documents[doc].replace('$','')
    assert 'PastPurchase' in text
    if doc=='appendix':assert 'within one percentage point of the benchmark' in text
    if doc!='main':
        assert all(a6cell(k,'contrast') in text for k in ('later_play','later_buy'))
        assert a6cell('later_mod_buy','interaction') in text
for model,term in [('later_play','contrast'),('later_buy','contrast'),('later_mod_buy','interaction')]:
    assert posterior(model).loc[term,'lo']>0
for v in ['played','purchase_log1p','PCA0_Bi_7d','PCA1_Bi_7d']:
    z=pd.read_csv(o/'later_descriptives.csv',index_col=0).loc[v]
    assert f'{z["mean"]:.3f} & {z["std"]:.3f} & {z["count"]:,.0f}' in documents['appendix']
# Compare both selected-metric tables directly with the 2011 and 2018 outputs.
for comment in ('ae.1',):
    table = reply_to(comment).split('Tables A7 and A8. Prediction in 2011 and 2018', 1)[1].split(r'\end{tabularx}', 1)[0]
    rows = [tex_cells(line) for line in table.splitlines() if ' & ' in line]
    assert len(rows) == 7 and all(len(row) == 3 for row in rows), comment
    for i, (label, task, metric) in enumerate(metrics[:3]):
        values = [score_cell(task, metric, key) for key in primary]
        assert rows[1+i] == ['2011 ' + label[0].lower() + label[1:]] + values, (comment, label)
        assert rows[4+i] == ['2018 ' + label[0].lower() + label[1:]] + [transfer_cells[key][i] for key in primary], (comment, label)
for key in primary:
    assert score_cell('engage','AUC',key).split('{')[1].split('}')[0] in reply_to('r2.2'), key
print('Verified A8 and the AE.1 response copy, 2018 AUC intervals and paired contrasts, and the three main-text summaries.')
# Verify the two relative errors from unrounded estimates in the respective cohorts.
early=forecast.loc[('engage','Brier','binary')]
b11=forecast.at[('engage','Brier','DD'),'score']
b18=frozen.at[('engage','DD'),'mse']
for value,base,delta,lo,hi,targets in [
    (early.score,b11,early.delta,early.low,early.high,['appendix']),
    (eng.mse,b18,eng.mse_delta,eng.mse_delta_low,eng.mse_delta_high,['appendix','response']),
]:
    assert np.isclose(value-base,delta) and lo<delta<hi
    relative=100*(1-value/base)
    for doc in documents:
        assert 'about '+f'{relative:.0f}'+r'\%' in documents[doc],doc
    claim=f'{delta:.4f} (95\\% CI [{lo:.4f}, {hi:.4f}])'
    for doc in targets:
        assert documents[doc].replace('$','').count(claim)==(2 if doc=='response' else 1),claim
    for doc in ('appendix','response'):
        for number in (value,base):
            assert f'{number:.4f}' in documents[doc]
    print(f'Engagement Brier score reduction relative to the benchmark: {relative:.2f}%')
print('Verified the paired Brier score differences in A7 and A8 and both transfer summaries in the response.')
# A7e compares the main holdout models with the same models after adding prior play.
lag=pd.read_csv(pdir/'lag_forecast.csv').set_index('model')
assert lag.index.is_unique and set(lag.index) == {'binary', 'DD'}
base=forecast.loc[('engage','AUC','binary')]
control=lag.loc['binary']
cases=[
    ('Main models (Table~A7)',base.score,forecast.at[('engage','AUC','DD'),'score'],base.delta,base.low,base.high),
    ('With previous-day controls',control.auc,lag.at['DD','auc'],control.delta,control.lo,control.hi),
]
panel=section('Table A7e.')
assert len([s for s in panel.splitlines() if ' & ' in s])==3
for label,score,ref,gap,lo,hi in cases:
    assert np.isclose(score-ref,gap) and 0<lo<=gap<=hi
    expected=f'{label} & {score:.4f} & {ref:.4f} & {gap:.4f} [{lo:.4f}, {hi:.4f}]'
    assert expected in panel,expected
assert f'{100*control.delta:.2f} percentage points (95\\% CI [{100*control.lo:.2f}, {100*control.hi:.2f}], Table~A7e)' in reply_to('se.1')
print('Verified both A7e rows and the paired prior-play comparison in SE.1.')

# The main table and interaction models use one common per-chain schedule.
a26 = section('Table A26. Sampling diagnostics').replace(',','')
main_diagnostics=[]
labels26=['Engagement (base)','Engagement','Logged purchase (base)','Logged purchase',
          'Logged purchase interaction','Purchase likelihood','Purchase amount among buyers',
          'Purchase likelihood interaction','Purchase amount among buyers interaction']
for label, name in zip(labels26,'base_play main_play base_buy main_buy mod_buy main_convert main_amount mod_convert mod_amount'.split()):
    d=posterior(name)
    assert d.chains.eq(4).all() and d.draws.eq(3000).all()
    expected=f'{label} & 4 & 3000 & {d.rhat.max():.4f} & {int(d.ess.min())}'
    assert expected in a26,expected
    main_diagnostics.append((d.rhat.max(),d.ess.min()))
main_r=max(v[0] for v in main_diagnostics[:7])
main_ess=min(v[1] for v in main_diagnostics[:7])
assert '1,000 iterations for warm-up and retain the next 3,000 draws' in documents['main']
assert f'{main_r:.4f} and the smallest bulk effective sample size is {int(main_ess):,}' in documents['main']
diag = pd.read_csv(checks/'diagnostics.csv')
part = section('Table A26a.').replace('~',' ').replace('--','–').replace(',','')
assert sum(' & ' in line and r'\hline' in line and 'bfseries' not in line for line in part.split(r'\end{longtable}',1)[0].splitlines())==len(diag)
for row in diag.itertuples():
    expected = f'{row.table} & {row.fits} & {row.chains} & {row.warmup} & {row.draws} & {row.max_rhat:.4f} & {int(row.min_bulk_ess)}'
    assert expected.replace(',','').replace('--','–')+r'\\' in part, expected

# Reconcile the guide and the survey model counts with the tables they describe.
def guide_rows(text):
    guide = text.split('Table A0. Guide to the online appendix',1)[1].split(r'\end{tabular}',1)[0]
    return [' '.join(line.split()) for line in guide.splitlines() if ' & ' in line and 'bfseries' not in line]

guide = guide_rows(documents['appendix'])
assert len(guide)==7 and guide == guide_rows(reply_to('se.4'))
assert 'A4a' in ' '.join(guide)
survey_table = section('Table A22').split(r'\end{tabularx}',1)[0]
shown_models = sum(' & ' in line and r'\CenterCI' in line for line in survey_table.splitlines())
full_models = len(pd.read_csv(checks/'full_survey.csv'))
total_models = diag.set_index('table').loc['A22','fits']
assert (shown_models,full_models)==(8,2) and total_models == shown_models + full_models
assert 'eight models in the table and two full-sample checks' in part

# The two estimates in R2.11 come from different sets of lagged controls.
weekly_play = pd.read_csv(checks/'recent_play.csv').set_index(['panel','model','term'])
with_login = weekly_play.loc[('A','days7_play','contrast'),'estimate']
without_login = posterior('replace_play').loc['contrast','estimate']
vif_max = pd.read_csv(o/'vif.csv').groupby('model').vif.max()
r211 = reply_to('r2.11')
assert f'from {with_login:.3f} to {without_login:.3f}' in r211
assert f"from {vif_max['days7_play']:.2f} to {vif_max['replace_play']:.2f}" in r211
print('Verified the A0 guide in SE.4, A22 model counts in A26a and both comparisons in R2.11.')

prior = pd.read_csv(checks/'field_refits.csv').query("run=='prior'").set_index(['prior_scale','model'])
for scale,label in [(.5,'Halved'),(1.,'As in Table~2'),(2.,'Doubled')]:
    expected = ' & '.join([label,ci(prior.loc[(scale,'main_play')]),ci(prior.loc[(scale,'main_buy')])])
    assert expected in section('Table A26b.'), expected

for name,marker,field in [('full_survey','Using all 417','contrast'),('tenure','Allowing the two slopes','estimate')]:
    for row in pd.read_csv(checks/(name+'.csv')).itertuples():
        assert ci(row,field=field) in section(marker), (name,row)

values = pd.read_csv(checks/'indicators.csv').set_index('measure').value
for key in ['mean_split','median_split']:
    assert f'{values[key]:.3f}' in documents['appendix'].split('We use the means because',1)[1].splitlines()[0]
for row in pd.read_csv(o/'vt2/measurement.csv').itertuples():
    assert f'{row.mean:.3f}' in section('In item order (Table~A12)').split('Hamiltonian Monte Carlo')[0]
print('Verified A.1, A7f, A16, A18a, A22, A26a, A26b and the latent measurement summary.')

# Match every row of Table A6a, and the 2018 two-part estimates in the response.
def check_two_part_2018():
    def cell(e,lo,hi,scale=1,digits=3):
        return f'{scale*e:.{digits}f} [{scale*lo:.{digits}f}, {scale*hi:.{digits}f}]'.replace('-0.000','0.000')
    body=section('Table A6a. ')+section('Table A6a, continued.')
    two=pd.read_csv(o/'checks/two_part_2018.csv').set_index(['source','treatment','model','part','term'],verify_integrity=True)
    week=pd.read_csv(o/'checks/within_week_2018.csv').set_index(['treatment','outcome','term'],verify_integrity=True)
    checked=0
    fits = set(k[:4] for k in two.index)
    assert fits == {('shop', t, m, part) for t in ('all', 'separate', 'observed')
                    for m in ('H2', 'H3') if t == 'all' or m == 'H3' for part in ('convert', 'amount')}
    for key in sorted(fits):
        if key[1]=='all' or key[2]=='H3':
            terms=['AM','CM','CM_minus_AM'] if key[2]=='H3' else ['PCA0_Bi_7d','PCA1_Bi_7d','C_minus_A']
            expected=' & '.join(cell(*two.loc[key+(t,),['estimate','lo','hi']]) for t in terms)
            assert expected in body,(key,expected)
            checked+=3
    for key in dict.fromkeys(k[:2] for k in week.index):
        scale=(100,2) if key[1]=='conversion' else (1,3)
        expected=' & '.join(cell(*week.loc[key+(t,),['estimate','lo','hi']],*scale) for t in ['AM','CM','CM_minus_AM'])
        assert expected in body,(key,expected)
        checked+=3
    reply=reply_to('se.5').replace('$','')
    for key,term in [(('shop','all','H2','amount'),'C_minus_A'),(('shop','all','H2','convert'),'C_minus_A'),
                     (('shop','all','H3','convert'),'CM_minus_AM'),(('shop','all','H3','amount'),'CM_minus_AM'),
                     (('shop','separate','H3','convert'),'CM_minus_AM'),(('shop','observed','H3','convert'),'CM_minus_AM')]:
        expected=cell(*two.loc[key+(term,),['estimate','lo','hi']])
        assert expected in reply,(key,expected)
    print(f'Table A6a: verified {checked} estimates and intervals, and six in the reply to SE.5.')
check_two_part_2018()

# Match the six rows in A16a and the repeated estimates in the response.
def check_two_part_controls():
    results=pd.read_csv(o/'checks/two_part_controls.csv')
    assert len(results)==12 and results.chains.eq(4).all() and results.warmup.eq(1000).all() and results.draws.eq(3000).all()
    assert len(results.drop_duplicates(['specification','part']))==10
    t=section('Table A16a.')
    index=results.set_index(['specification','part','contrast'])
    assert index.index.is_unique
    labels=['Two-part model','Level and level squared','Network controls','January 27','Tenure at or above','Tenure below']
    keys=[('main','contrast'),('level','contrast'),('network','contrast'),('event','contrast'),('tenure','high'),('tenure','low')]
    for tag,(spec,level) in zip(labels,keys):
        row=next(l for l in t.splitlines() if l.startswith(tag))
        for part in ['convert','amount']:
            entry=index.loc[(spec,part,level)]
            assert ci(entry) in row,(tag,part)
            if spec=='level':assert ci(entry) in docs['response']
            if spec=='main':
                ref=posterior('main_'+part).loc['contrast']
                assert ci(entry)==ci(ref)
    assert f'{results.max_rhat.max():.3f}' in t and f'{int(results.min_ess.min()):,}' in t
    print('Table A16a matched all 12 contrasts, their intervals, the main estimates and the two response estimates.')
check_two_part_controls()

# Check the row, column and outcome as well as the magnitudes. This distinguishes
# similarly sized estimates across the 2018 checks and survey comparisons.
def check_revision_tables():
    def check_row(body, label, values):
        expected = ' & '.join([label, *values])
        assert any(s.startswith(expected + r'\\') for s in body.splitlines()), expected

    field = section('Table A16. ')
    for label, outcome in [('Engagement','play'),('Logged purchase','buy')]:
        fit = pd.read_csv(o/'posterior'/('nofatigue_'+outcome+'.csv')).set_index('term',verify_integrity=True)
        assert 'log_total_num_fatigue_exhausted_7d' not in fit.index
        check_row(field, label+', without Fatigue', [ci(fit.loc[k]) for k in ['PCA0_Bi_7d','PCA1_Bi_7d','contrast']])

    vt = pd.read_csv(o/'round3/VT1_companions.csv').set_index(['comparison','scores','term'],verify_integrity=True)
    survey = section('Table A34. ')
    for measure in ['Survey','Episode']:
        rows = [ci(vt.loc[('Friends or guild members versus others', measure, term)])
                for term in ['Agentic','Communal','Communal minus Agentic']]
        check_row(survey, measure+' scores, play companions', rows)
        assert ci(vt.loc[('Any companion versus alone',measure,'Communal minus Agentic')]) in survey
    print('Verified both A16 models without Fatigue and the A34 companion comparisons.')

check_revision_tables()

# A4a reports the same paired contrasts in the appendix and AE-9.
support = pd.read_csv(o/'checks/support_weights.csv').set_index('model',verify_integrity=True)
ae9 = reply_to('ae.9')
assert 'Table~A4a' in documents['main'] and 'Table A4a.' in ae9
assert 'do not report a separate version weighted by support' not in ae9
rows = {'main_play':'H1. Engagement', 'main_buy':'H2. Logged purchase',
        'main_convert':'H2. Purchase likelihood', 'main_amount':'H2. Amount among buyers',
        'mod_buy':'H3. Logged purchase', 'mod_convert':'H3. Purchase likelihood',
        'mod_amount':'H3. Amount among buyers'}
assert set(rows) == set(support.index)
for name, label in rows.items():
    term = 'interaction' if name.startswith('mod_') else 'contrast'
    original = pd.read_csv(o/'posterior'/(name+'.csv')).set_index('term').loc[term]
    weighted = support.loc[name]
    assert weighted.term == term
    expected = ' & '.join([label, ci(original), ci(weighted)])
    assert expected in section('Table A4a.') and expected in ae9, expected
print('Verified both sets of contrasts and intervals in A4a and AE-9.')
