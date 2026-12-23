"""Scale-independent conversion ranking and target-period calibration."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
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


def align_unlabeled_features(train, target):
    """Align feature marginals using covariates only, preserving ties."""
    aligned = target.copy()
    for axis in (0, 1):
        flag, score = f"PCA{axis}_Bi_7d", f"PCA{axis}_7d"
        cutoff = np.quantile(target[score], 1 - train[flag].mean(), method="inverted_cdf")
        aligned[flag] = target[score].gt(cutoff).astype(int)
    for column in ("DD_PC1", "DD_PC2"):
        percentile = (rankdata(target[column].to_numpy()) - .5) / len(target)
        aligned[column] = np.quantile(train[column], percentile)
    return aligned


@threadpool_limits.wrap(limits=1)
def conversion_comparison(train, target):
    aligned = conversion_panel(align_unlabeled_features(train, target))
    train, target = conversion_panel(train), conversion_panel(target)
    y = target.conversion.to_numpy()
    groups = target.characterid
    folds = list(GroupKFold(n_splits=5).split(y, groups=groups))
    controls = ["log_total_num_login_7d"]
    ac = ["PCA0_Bi_7d", "PCA1_Bi_7d"]
    dd = ["DD_PC1", "DD_PC2"]
    representations = {"PastLogin": [], "A/C": ac, "DD-PCA-2": dd, "DD-PCA-2 plus A/C": dd + ac}
    forecasts = {}
    amounts = {}
    for name, features in representations.items():
        columns = controls + features
        x_train, x_target = train[columns].to_numpy(float), target[columns].to_numpy(float)
        if not np.isfinite(x_train).all() or not np.isfinite(x_target).all():
            raise ValueError(f"Non-finite conversion features for {name}")
        z = fitted_score(x_train, train.conversion, x_target)
        forecasts["frozen", name] = expit(z)
        forecasts["unlabeled distribution alignment", name] = expit(
            fitted_score(x_train, train.conversion, aligned[columns].to_numpy(float))
        )
        prior, affine, refit, refit_history, spend, mean = (np.empty_like(z) for _ in range(6))
        observed_amount = target.purchase_log1p.to_numpy()
        history = target["logPurchase_lag7"].to_numpy()
        x_history = np.column_stack([x_target, history])
        for fit, test in folds:
            yf = y[fit]
            delta = brentq(lambda d: expit(z[fit] + d).mean() - yf.mean(), -100, 100)
            prior[test] = expit(z[test] + delta)
            # A nonnegative slope keeps the frozen ranking within each evaluation fold.
            recalibrated = LogisticRegression(C=1e4, max_iter=500).fit(z[fit, None], yf)
            if recalibrated.coef_[0, 0] < 0:
                affine[test] = yf.mean()
            else:
                affine[test] = recalibrated.predict_proba(z[test, None])[:, 1]
            refit[test] = expit(fitted_score(x_target[fit], yf, x_target[test]))
            refit_history[test] = expit(fitted_score(x_history[fit], yf, x_history[test]))
            spend[test] = prior[test] * observed_amount[fit][yf == 1].mean()
            mean[test] = observed_amount[fit].mean()
        forecasts["local prevalence calibration", name] = prior
        forecasts["local intercept and slope", name] = affine
        forecasts["local logistic", name] = refit
        forecasts["local logistic plus shop history", name] = refit_history
        amounts[name] = (spend, mean)

    ids, players = pd.factorize(groups, sort=True)
    weights = np.random.default_rng(SEED).multinomial(len(players), np.full(len(players), 1 / len(players)), size=2000)
    summary, paired, spending = [], [], []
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
            for left, right in (("A/C", "PastLogin"), ("A/C", "DD-PCA-2"), ("DD-PCA-2 plus A/C", "DD-PCA-2")):
                point, draws = results[left]
                benchmark, reference = results[right]
                lo, hi = np.quantile(draws-reference, [.025, .975])
                paired.append(dict(mode=mode, metric=metric, representation=left, comparator=right,
                                   difference=point-benchmark, lo95=lo, hi95=hi))
    y_amount = target.purchase_log1p.to_numpy()
    for name, (prediction, baseline) in amounts.items():
        rmse = np.sqrt(np.mean((y_amount-prediction)**2))
        baseline_rmse = np.sqrt(np.mean((y_amount-baseline)**2))
        delta = np.sqrt(weighted_errors(y_amount, prediction, ids, weights)) - np.sqrt(weighted_errors(y_amount, baseline, ids, weights))
        lo, hi = np.quantile(delta, [.025, .975])
        spending.append(dict(representation=name, rmse=rmse, local_mean_rmse=baseline_rmse,
                             difference=rmse-baseline_rmse, lo95=lo, hi95=hi))
    return pd.DataFrame(summary), pd.DataFrame(paired), pd.DataFrame(spending)
