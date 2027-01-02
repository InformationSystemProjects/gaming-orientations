"""Field refits for Tables A26a–b. All estimates pair the two slopes draw by draw."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ThreadPoolExecutor
import arviz as az
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from estimate import design, A, out
import sampling

destination = out.parent / 'checks'
models = ('main_play','main_buy')


def refits(model, runs):
    x, y, g, terms, binary = design(model)
    terms = terms + (['player_sd'] if binary else ['player_sd','error_sd'])
    def chain(spec):
        label, scale, warm, keep, j = spec
        seed = 20261212 + j
        if binary:
            b, info = sampling.fit_chain(x, y, g, seed, warm, keep, True, (14,22), scale)
            return b, list(info.values())[-1]
        return sampling.fit_gaussian(x, y, g, seed, warm, keep, scale), 0.
    specs = [(*run,j) for run in runs for j in range(4)]
    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 1)) as pool:
        results = list(pool.map(chain, specs))
    for i,(label,scale,warm,keep) in enumerate(runs):
        b, gaps = zip(*results[4*i:4*i+4])
        vals = dict(zip(terms, np.stack(b).transpose(2,0,1)))
        a, c = [vals[t] for t in A]
        vals['contrast'] = a-c if model.endswith('_play') else c-a
        if 'AM' in terms:
            vals.update(interaction=vals['CM']-vals['AM'],multi_A=a+vals['AM'],
                        multi_C=c+vals['CM'],multi_gap=c+vals['CM']-a-vals['AM'])
        diag = az.summary(vals,round_to='none')
        v = vals['contrast']
        print(model, label, diag.r_hat.max(), diag.ess_bulk.min(), flush=True)
        yield [model,label,scale,len(y),int(g.max()+1),4,warm,keep,v.mean(),
               *np.quantile(v,[.025,.975]),diag.r_hat.max(),diag.ess_bulk.min(),max(gaps)]


if __name__ == '__main__':
    destination.mkdir(exist_ok=True)
    rows = []
    with threadpool_limits(1):
        for model in models:
            runs = [('prior', scale, 1000, 3000) for scale in (.5,1.,2.)]
            rows.extend(refits(model, runs))
    pd.DataFrame(rows,columns='model run prior_scale n players chains warmup draws estimate lo hi max_rhat min_ess grid_gap'.split()).to_csv(destination/'field_refits.csv',index=False)
