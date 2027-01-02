"""Purchase likelihood in 2018 predicted with fixed 2011 coefficients."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .round3_prediction import SEED, resampled_auc, weighted_errors


def conversion_panel(panel):
    data = panel.loc[panel.played.eq(1)].reset_index(drop=True)
    if not data.conversion.isin([0, 1]).all() or not data.conversion.eq(data.purchase_log1p.gt(0)).all():
        raise ValueError("Conversion must indicate positive recorded purchase on engaged days")
    return data


def fitted_score(x, y, target):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
    return model.fit(x, y).decision_function(target)


@threadpool_limits.wrap(limits=1)
def conversion_comparison(train, target):
    train, target = conversion_panel(train), conversion_panel(target)
    y = target.conversion.to_numpy()
    groups = target.characterid
    controls = ["log_total_num_login_7d", "log_total_num_purchases_7d"]
    ac = ["PCA0_Bi_7d", "PCA1_Bi_7d"]
    dd = ["DD_PC1", "DD_PC2"]
    representations = {"A/C": ac, "DD-PCA-2": dd}
    forecasts = {}
    for name, features in representations.items():
        columns = controls + features
        x_train, x_target = train[columns].to_numpy(float), target[columns].to_numpy(float)
        if not np.isfinite(x_train).all() or not np.isfinite(x_target).all():
            raise ValueError(f"Non-finite conversion features for {name}")
        forecasts["frozen", name] = expit(fitted_score(x_train, train.conversion, x_target))

    ids, players = pd.factorize(groups, sort=True)
    weights = np.random.default_rng(SEED).multinomial(len(players), np.full(len(players), 1 / len(players)), size=2000)
    summary, paired = [], []
    for (mode, name), p in forecasts.items():
        summary.append(dict(mode=mode, representation=name, auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                            brier=np.mean((y-p)**2), mean_prediction=p.mean(), observed_rate=y.mean(), n=len(y), players=len(players)))
    for mode in dict.fromkeys(key[0] for key in forecasts):
        predictions = {name: forecasts[mode, name] for name in representations}
        for metric in ("AUC", "Brier"):
            def metric_draws(p):
                if metric == "AUC":
                    return roc_auc_score(y, p), resampled_auc(y, p, ids, weights)
                return np.mean((y-p)**2), weighted_errors(y, p, ids, weights)

            results = {name: metric_draws(p) for name, p in predictions.items()}
            if metric == "AUC":
                for entry in summary:
                    if entry["mode"] == mode:
                        draws = results[entry["representation"]][1]
                        entry["auc_low"], entry["auc_high"] = np.quantile(draws, [.025, .975])
            for left, right in (("A/C", "DD-PCA-2"),):
                point, draws = results[left]
                benchmark, reference = results[right]
                lo, hi = np.quantile(draws-reference, [.025, .975])
                paired.append(dict(mode=mode, metric=metric, representation=left, comparator=right,
                                   difference=point-benchmark, lo95=lo, hi95=hi))
    return pd.DataFrame(summary), pd.DataFrame(paired)
