"""Reconstruct the rows of Table A26a from model-level diagnostics."""
from pathlib import Path
import pandas as pd

out = Path(__file__).resolve().parents[1] / 'output/2026'
dest = out / 'checks'
groups = {
    'A3': 'event_play event_buy',
    'A4': 'main_intensity main_convert',
    'A6': ('later_play later_buy later_mod_buy later_split_mod_buy '
           'later_observed_mod_buy'),
    'A14, Panel D': 'replace_play replace_buy',
    'A16': 'level_play level_buy nofatigue_play nofatigue_buy network_play network_buy',
    'A18a': 'mod_buy mod_convert mod_amount past_mod_buy',
}


def summarize():
    rows = []
    def add(label, warmup, draws, d, rh='rhat', ess='ess'):
        assert warmup >= 1000 or (warmup == 0 and label in {'A22', 'A33, item means', 'A34'})
        assert draws >= 3000
        assert len(d) and d[[rh,ess]].notna().all().all()
        rows.append([label,len(d),4,warmup,draws,d[rh].max(),d[ess].min()])
    for label,names in groups.items():
        models = pd.concat([pd.read_csv(out/'posterior'/(m+'.csv')) for m in names.split()])
        assert models.chains.eq(4).all()
        for draws, fits in models.groupby('draws',sort=False):
            d = fits.groupby('model').agg({'rhat':'max','ess':'min'})
            add(label, 1000,draws,d)
    weights = pd.read_csv(dest/'support_weights.csv')
    assert len(weights) == 7 and weights.chains.eq(4).all()
    for keep, fits in weights.groupby('draws'):
        add('A4a', 1000, keep, fits, 'max_rhat', 'min_bulk_ess')
    later = pd.read_csv(dest/'two_part_2018.csv')
    assert later.chains.eq(4).all() and later.warmup.eq(1000).all() and later.draws.eq(3000).all()
    per_fit = later.groupby(['source','treatment','model','part']).agg({'rhat':'max','ess':'min'})
    assert len(per_fit)==8 and later.source.eq('shop').all()
    add('A6a',1000,3000,per_fit)
    runs = pd.read_csv(dest/'field_refits.csv')
    assert runs.chains.eq(4).all()
    assert runs.run.eq('prior').all() and len(runs)==6
    for (warm,keep),d in runs.groupby(['warmup','draws']):
        add('Prior scales',warm,keep,d,'max_rhat','min_ess')
    recent = pd.read_csv(dest/'recent_play.csv')
    assert recent.chains.eq(4).all() and recent.warmup.eq(1000).all() and recent.draws.eq(3000).all()
    per_fit = recent.groupby(['panel','model']).agg({'rhat':'max','ess':'min'})
    assert len(per_fit)==10 and set(recent.panel)=={'A','B'}
    add('A14, Panels A--C',1000,3000,per_fit)
    original = pd.read_csv(out/'round3/intention_diagnostics.csv')
    assert original.independent_batches.eq(4).all() and original.draws_per_batch.eq(3000).all()
    full = pd.read_csv(dest/'full_survey.csv').rename(columns={'maxRhat':'max_rhat','minESS':'min_bulk_ess'})
    # Six continuous models and two binary models in A22, plus two full-sample estimates in its note.
    shown = original[original.model.str.contains('_continuous_|_double_prior_')]
    assert len(shown)==8 and len(full)==2
    add('A22',0,3000,pd.concat([shown,full]),'max_rhat','min_bulk_ess')
    latent = pd.read_csv(out/'vt2/checks.csv')
    assert latent.chains.eq(4).all()
    for draws, label in [(20000,'Table 3 and A33'),(3000,'A33, rows 3–4')]:
        add(label,1000,draws,latent[latent.retained==draws],'maxRhat','minBulk')
    refit = pd.read_csv(dest/'latent_refit.csv')
    assert refit.chains.eq(4).all() and refit.warmup.eq(1000).all() and refit.retained.eq(3000).all()
    add('Table 3, first 3,000',1000,3000,refit,'maxRhat','minBulk')
    supp = pd.read_csv(out/'supplement.csv')
    add('A33, separate factors',1000,8000,supp[supp.source=='latent'])
    add('A33, item means',0,3000,supp[supp.source.isin(['preference','mode'])])
    add('A34',0,3000,supp[supp.source.isin(['episode','binary','scale'])])
    return pd.DataFrame(rows,columns='table fits chains warmup draws max_rhat min_bulk_ess'.split())


if __name__=='__main__':
    summarize().to_csv(dest/'diagnostics.csv',index=False)
