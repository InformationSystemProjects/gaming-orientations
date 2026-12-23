"""Purchase shift diagnostics and player-disjoint adaptation on the logged scale."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits


def fit_forecast(x, y, target, method):
    def components(model, degree):
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), model)

    if method == "mean":
        return DummyRegressor().fit(x, y).predict(target)
    if method == "ridge":
        return components(Ridge(alpha=10), 1).fit(x, y).predict(target)
    if method == "ridge_interactions":
        return components(Ridge(alpha=30), 2).fit(x, y).predict(target)
    positive = y > 0
    degree = 2 if method == "two_part_interactions" else 1
    p = components(LogisticRegression(C=.1, max_iter=500), degree).fit(x, positive).predict_proba(target)[:, 1]
    amount = components(Ridge(alpha=30), degree).fit(x[positive], y[positive]).predict(target)
    return p * np.maximum(amount, 0)


@threadpool_limits.wrap(limits=1)
def local_adaptation(panel):
    panel = panel.loc[panel.played.eq(1)].reset_index(drop=True)
    y = panel.purchase_log1p.to_numpy()
    players = panel.characterid.to_numpy()
    methods = ("ridge", "ridge_interactions", "two_part", "two_part_interactions")
    ac = ["PCA0_Bi_7d", "PCA1_Bi_7d"]
    dd = ["DD_PC1", "DD_PC2"]
    local_history = ["logPurchase_lag7"]
    representations = {"A/C": ac, "DD-PCA-2": dd, "History only": [],
                       "A/C + native history": ac + local_history, "DD-PCA-2 + native history": dd + local_history,
                       "Native history only": local_history,
                       "A/C + DD-PCA-2 + native history": ac + dd + local_history}
    rows, selection, paired = [], [], []
    forecasts = {}
    for name, predictors in representations.items():
        x = panel[[*predictors, "log_total_num_login_7d"]].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError(f"Missing features in 2018 adaptation: {name}")
        predictions = {method: np.empty(len(y)) for method in (*methods, "mean", "selected")}
        for fold, (train, test) in enumerate(GroupKFold(5).split(x, groups=players), 1):
            inner = list(GroupKFold(4).split(x[train], groups=players[train]))
            errors = {}
            for method in methods:
                sq = np.concatenate([
                    (y[train[b]] - fit_forecast(x[train[a]], y[train[a]], x[train[b]], method)) ** 2
                    for a, b in inner
                ])
                errors[method] = np.mean(sq)
            chosen = min(errors, key=errors.get)
            selection.extend(dict(representation=name, fold=fold, learner=method, selected=method == chosen,
                                  inner_rmse=np.sqrt(value)) for method, value in errors.items())
            for method in (*methods, "mean"):
                predictions[method][test] = fit_forecast(x[train], y[train], x[test], method)
            predictions["selected"][test] = predictions[chosen][test]
        for method, pred in predictions.items():
            rows.append(dict(representation=name, method=method, rmse=np.sqrt(np.mean((y-pred)**2)),
                             n=len(y), players=len(np.unique(players))))
        forecasts[name] = predictions
    from .round3_prediction import SEED, weighted_errors

    ids, unique = pd.factorize(players, sort=True)
    weights = np.random.default_rng(SEED).multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=2000)
    selected = forecasts["A/C"]["selected"]
    selected_draws = np.sqrt(weighted_errors(y, selected, ids, weights))
    for name, comparator in (("A/C ridge", forecasts["A/C"]["ridge"]), ("Local mean", forecasts["A/C"]["mean"]),
                             ("DD-PCA-2 selected", forecasts["DD-PCA-2"]["selected"]),
                             ("History only selected", forecasts["History only"]["selected"])):
        draws = selected_draws - np.sqrt(weighted_errors(y, comparator, ids, weights))
        lo, hi = np.quantile(draws, [.025, .975])
        paired.append(dict(representation="A/C", comparator=name, difference=np.sqrt(np.mean((y-selected)**2))-np.sqrt(np.mean((y-comparator)**2)),
                           lo95=lo, hi95=hi))
    enriched = forecasts["A/C + native history"]["selected"]
    enriched_draws = np.sqrt(weighted_errors(y, enriched, ids, weights))
    for name, other in (("A/C same common inputs", selected),
                        ("DD-PCA-2 + native history", forecasts["DD-PCA-2 + native history"]["selected"]),
                        ("Native history only", forecasts["Native history only"]["selected"])):
        draws = enriched_draws - np.sqrt(weighted_errors(y, other, ids, weights))
        lo, hi = np.quantile(draws, [.025, .975])
        paired.append(dict(representation="A/C + native history", comparator=name, difference=np.sqrt(np.mean((y-enriched)**2))-np.sqrt(np.mean((y-other)**2)),
                           lo95=lo, hi95=hi))
    combined = forecasts["A/C + DD-PCA-2 + native history"]["selected"]
    dd_history = forecasts["DD-PCA-2 + native history"]["selected"]
    contrast = np.sqrt(weighted_errors(y, combined, ids, weights)) - np.sqrt(weighted_errors(y, dd_history, ids, weights))
    lo, hi = np.quantile(contrast, [.025, .975])
    paired.append(dict(representation="A/C + DD-PCA-2 + native history", comparator="DD-PCA-2 + native history",
                       difference=np.sqrt(np.mean((y-combined)**2))-np.sqrt(np.mean((y-dd_history)**2)),
                       lo95=lo, hi95=hi))
    return pd.DataFrame(rows), pd.DataFrame(selection), pd.DataFrame(paired)
