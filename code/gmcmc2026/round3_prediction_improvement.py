"""Select prediction learners within the 2011 training window and audit 2018 recalibration."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .round3_prediction import SEED, VARIANTS, resampled_auc, weighted_errors


def forecast(train, target, features, outcome, learner):
    x, t = train[features], target[features]
    medians = x.median().fillna(0)
    x, t = x.fillna(medians), t.fillna(medians)
    y = train[outcome].to_numpy()

    if learner == "linear":
        classifier = outcome != "purchase_log1p"
        fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500) if classifier else Ridge(alpha=1))
        fit.fit(x, y)
        return fit.predict_proba(t)[:, 1] if classifier else fit.predict(t)

    params = dict(max_leaf_nodes=7 if learner != "boosted_15" else 15,
                  min_samples_leaf=100, max_iter=100, learning_rate=.07,
                  l2_regularization=2, early_stopping=False, random_state=SEED)
    if outcome != "purchase_log1p":
        return HistGradientBoostingClassifier(**params).fit(x, y).predict_proba(t)[:, 1]
    if learner == "two_part":
        positive = y > 0
        incidence = HistGradientBoostingClassifier(**params).fit(x, positive).predict_proba(t)[:, 1]
        amount = HistGradientBoostingRegressor(**params).fit(x.loc[positive], y[positive]).predict(t)
        return incidence * amount
    return HistGradientBoostingRegressor(**params).fit(x, y).predict(t)


def score(outcome, y, prediction):
    if outcome == "purchase_log1p":
        return np.sqrt(np.mean((y - prediction) ** 2))
    return roc_auc_score(y, prediction)


@threadpool_limits.wrap(limits=1)
def evaluate_candidates(train, test, features, controls):
    dates = pd.to_datetime(train.date)
    cutoff = np.sort(dates.unique())[-3]
    inner, validation = train.loc[dates < cutoff], train.loc[dates >= cutoff]
    validation_scores, results = [], []
    for outcome in ("played", "conversion", "purchase_log1p"):
        fit, val, full, holdout = (inner, validation, train, test)
        if outcome != "played":
            fit, val, full, holdout = [frame.loc[frame.played.eq(1)] for frame in (fit, val, full, holdout)]
        ac = features["A/C"] + controls
        learners = ("linear", "boosted_7", "boosted_15")
        if outcome == "purchase_log1p":
            learners += ("two_part",)
        scores = {}
        for learner in learners:
            prediction = forecast(fit, val, ac, outcome, learner)
            scores[learner] = score(outcome, val[outcome].to_numpy(), prediction)
        selected = (min if outcome == "purchase_log1p" else max)(scores, key=scores.get)
        validation_scores.extend(dict(outcome=outcome, learner=name, metric="RMSE" if outcome == "purchase_log1p" else "AUC",
                                      score=value, selected=name == selected, training_last_day=str(dates[dates < cutoff].max().date()),
                                      validation_first_day=str(pd.Timestamp(cutoff).date()), validation_last_day=str(dates.max().date()))
                                 for name, value in scores.items())
        competitors = {
            "A/C linear": (ac, "linear"),
            "A/C selected": (ac, selected),
            "DD-PCA-2, same learner": (features["DD-PCA-2"] + controls, selected),
            "Controls only, same learner": (controls, selected),
        }
        y = holdout[outcome].to_numpy()
        player, ids = pd.factorize(holdout.characterid, sort=True)
        weights = np.random.default_rng(SEED).multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=2000)
        predictions = {name: forecast(full, holdout, predictors, outcome, learner)
                       for name, (predictors, learner) in competitors.items()}
        metrics = ("RMSE",) if outcome == "purchase_log1p" else ("AUC", "Brier")
        for metric in metrics:
            def metric_draws(p):
                if metric == "AUC":
                    return roc_auc_score(y, p), resampled_auc(y, p, player, weights)
                observed, draws = np.mean((y-p)**2), weighted_errors(y, p, player, weights)
                return (np.sqrt(observed), np.sqrt(draws)) if metric == "RMSE" else (observed, draws)

            summaries = {name: metric_draws(p) for name, p in predictions.items()}
            chosen, chosen_draws = summaries["A/C selected"]
            for name, (estimate, draws) in summaries.items():
                lo, hi = np.quantile(chosen_draws - draws, [.025, .975])
                results.append(dict(outcome=outcome, metric=metric, representation=name,
                                    learner=competitors[name][1], score=estimate,
                                    selected_minus_comparator=chosen-estimate, lo95=lo, hi95=hi,
                                    n=len(y), players=len(ids)))
    return pd.DataFrame(validation_scores), pd.DataFrame(results)
