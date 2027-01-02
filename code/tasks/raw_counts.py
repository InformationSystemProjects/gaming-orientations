"""Nine-action robustness check for Section 4.8, Appendix A.5 and SE.1.

The model replaces the two A&C indicators with ln(1 + seven-day count) of each of the nine major
actions. Samples, controls, estimators and player bootstrap follow mean_pred.py, mean_transfer.py and
round3_conversion_transfer.py. Coefficients are fixed at their 2011 values for 2018.
The A&C and data-driven scores must equal the saved rows of Tables A7 and A8.

Usage: python tasks/raw_counts.py [raw_counts.csv]   (default: raw_counts.csv in the data directory)
Writes output/2026/prediction/raw_counts.csv. Differences are A&C minus the activity counts.
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import mean_pred as core
from build_raw_counts import KEYS, NINE, validate_counts
from gmcmc2026.binary_measurement2018 import binary_columns, frozen_cutoffs
from gmcmc2026.round3_conversion_transfer import conversion_panel, fitted_score
from gmcmc2026.round3_prediction import resampled_auc, weighted_errors
from loader import inputs

A, B, D = core.A, core.B, core.D
COUNTS = ['N_' + a for a in NINE]
MODELS = {'binary': A, 'DD': D, 'counts': COUNTS}
CONTROLS = ['log_total_num_login_7d', 'log_total_num_purchases_7d']


def add_counts(panel, counts):
    x = panel[KEYS].astype({'characterid': str}).merge(counts, on=KEYS, how='left', validate='1:1')
    assert x[NINE].notna().all().all()
    panel[COUNTS] = np.log1p(x[NINE].to_numpy(float))


def predict(train, test, name, features):
    spec = replace(core.r.model_specifications([name])[0], predictors=tuple(features))
    m = core.prepare_model_data(train, spec, core.cfg)
    e = core.prepare_model_data(test, spec, core.cfg, transform=m.transform)
    assert list(m.predictor_names[:len(features)]) == list(features)
    p = np.column_stack([np.ones(len(e.x)), e.x, e.x_player[e.group_index]]) @ core.fit(m)[0]
    return e.outcome.astype(float), e.frame.characterid, expit(p) if spec.family == 'bernoulli' else p


def scores(year, task, y, ids, predictions, resamples):
    index, players = pd.factorize(ids, sort=True)
    n = len(players)
    weights = np.random.default_rng(20261128).multinomial(n, np.full(n, 1 / n), size=resamples)
    for metric in ['AUC', 'Brier'] if task in ('engage', 'conversion') else ['RMSE']:
        result = {}
        for model, p in predictions.items():
            if metric == 'AUC':
                result[model] = roc_auc_score(y, p), resampled_auc(y, p, index, weights)
            else:
                power = .5 if metric == 'RMSE' else 1.
                result[model] = np.mean((y - p) ** 2) ** power, weighted_errors(y, p, index, weights) ** power
        point, draws = result['binary']
        for model, (score, boot) in result.items():
            assert np.isfinite(boot).all()
            low, high = np.quantile(boot, [.025, .975])
            lo, hi = np.quantile(draws - boot, [.025, .975])
            yield dict(year=year, task=task, metric=metric, model=model, n=len(y), players=n, score=score, score_low=low,
                       score_high=high, ac_minus=point - score, ac_minus_low=lo, ac_minus_high=hi)


@threadpool_limits.wrap(limits=1)
def main(source):
    counts = pd.read_csv(source, dtype={'characterid': str}, parse_dates=['date'])
    panels = [core.read(name)[KEYS] for name in ("forecast", "cohort2018")]
    validate_counts(counts, pd.concat(panels, ignore_index=True))
    rows = []
    train, test = [core.recode(core.data('2011_temporal_' + n)) for n in ('train', 'test')]
    for ds in (train, test):
        add_counts(ds.panel, counts)
    for task in ('engage', 'conversion', 'purchase', 'engagement_intensity'):
        predictions = {}
        for model, features in MODELS.items():
            y, ids, predictions[model] = predict(train, test, f'temporal2011_{task}_theory_ac', features)
        rows += scores(2011, task, y, ids, predictions, 1000)
        print(2011, task, flush=True)

    train, test = core.recode(core.data('2011_frozen_benchmark_train')), core.data('2018_frozen_benchmark')
    f, t = train.panel, test.panel
    basis = core.read('transfer_basis')
    assert f[KEYS].reset_index(drop=True).equals(basis[KEYS].reset_index(drop=True))
    cuts, _ = frozen_cutoffs(basis[B], f[A])
    t[A] = binary_columns(t, cuts)
    for ds in (train, test):
        add_counts(ds.panel, counts)
    for task in ('engage', 'conversion', 'purchase'):
        predictions = {}
        for model, features in MODELS.items():
            if task == 'conversion':
                a, b = conversion_panel(f), conversion_panel(t)
                columns = CONTROLS + features
                predictions[model] = expit(fitted_score(a[columns].to_numpy(float), a.conversion, b[columns].to_numpy(float)))
                y, ids = b.conversion.to_numpy(float), b.characterid
            else:
                y, ids, predictions[model] = predict(train, test, f'transfer2018_{task}_theory_ac', features)
        rows += scores(2018, task, y, ids, predictions, 2000 if task == 'conversion' else 1000)
        print(2018, task, flush=True)

    result = pd.DataFrame(rows)
    s = result.set_index(['year', 'task', 'metric', 'model'], verify_integrity=True)
    # The A&C and data-driven rows must equal the saved rows of Tables A7 and A8.
    saved = pd.read_csv(core.out / 'prediction.csv').query("model != 'counts'")
    for row in saved.itertuples():
        mine = s.loc[(2011, row.task, row.metric, row.model)]
        np.testing.assert_allclose(mine[['score', 'score_low', 'score_high']].astype(float), [row.score, row.score_low, row.score_high], atol=1e-5)
    fixed = pd.read_csv(core.out / 'transfer_frozen.csv').set_index(['task', 'model'])
    buy = pd.read_csv(core.out / 'transfer_conversion.csv').set_index('representation')
    for model, name in (('binary', 'A/C'), ('DD', 'DD-PCA-2')):
        checks = [(s.score[2018, 'engage', 'AUC', model], fixed.score['engage', model]),
                  (s.score[2018, 'engage', 'Brier', model], fixed.mse['engage', model]),
                  (s.score[2018, 'purchase', 'RMSE', model], fixed.score['purchase', model]),
                  (s.score[2018, 'conversion', 'AUC', model], buy.auc[name])]
        np.testing.assert_allclose(*zip(*checks), atol=1e-5)
    result.to_csv(core.out / 'raw_counts.csv', index=False)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else inputs / 'raw_counts.csv')
