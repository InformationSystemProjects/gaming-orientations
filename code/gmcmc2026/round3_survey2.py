"""Validation Test 2 on the fielded 1–7 intention items."""

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import softmax




TASK = "round3_validation2_intentions"
OUTCOMES = ("EngagementIntention", "PurchaseIntention")
ORIENTATIONS = ["AgencyImportance", "CommunionImportance"]
ORDINAL = {
    "PlayFrequencyWeekly": ("几乎不玩", "1 - 5 小时", "5 - 20 小时", "> 20 小时"),
    "MonthlySpendingLevel": ("几乎没有", "＜ 100", "100 - 648", "> 648"),
    "LastPlayRecency": ("超过一年或从未玩过", "一年以内", "一个月以内", "一周以内"),
    "AgeGroup": ("18岁以下", "18~25", "26~30", "31~40", "41~50", "51~60", "60以上"),
    "Gender": ("女", "男"),
}


def posterior_draws(x, y, seed, grid_size=3201, prior_scale=1):
    """Integrate the residual SD on a log grid, then draw coefficients conditionally."""
    means = np.r_[4., np.zeros(x.shape[1]-1)]
    scales = np.r_[2., np.ones(x.shape[1]-1)] * prior_scale
    left, singular, basis = np.linalg.svd(x * scales, full_matrices=False)
    residual = y - x @ means
    projected = left.T @ residual
    orthogonal_ss = max(float(residual @ residual - projected @ projected), 0.)
    grid = np.geomspace(.1, 10, grid_size)
    variance = grid[:, None]**2 + singular**2
    # The log-grid quadrature includes the Jacobian for the half-Normal prior.
    log_weights = -0.5 * ((len(y)-len(singular))*np.log(grid**2) + np.log(variance).sum(axis=1)
                          + orthogonal_ss/grid**2 + (projected**2/variance).sum(axis=1) + (grid/(2*prior_scale))**2)
    weights = softmax(log_weights + np.log(grid))
    if weights[:10].sum() + weights[-10:].sum() > 1e-8:
        raise ValueError("Residual-scale grid truncates material posterior mass")
    rng = np.random.default_rng(seed)
    sigma = rng.choice(grid, size=(4, 3000), p=weights)
    variance = sigma[..., None]**2 + singular**2
    condition = (projected*singular)/variance + rng.normal(size=variance.shape)*sigma[..., None]/np.sqrt(variance)
    return (condition @ basis) * scales + means, sigma, float(weights @ grid)


def run(config):
    (Path(config["output_root"]) / "round3").mkdir(parents=True, exist_ok=True)


    root = Path(config["project_root"])
    output = Path(config["output_root"])
    source = root / "data/VT2.csv"
    raw = pd.read_csv(source, usecols=["InvalidFlag", *OUTCOMES, *ORIENTATIONS, *ORDINAL])
    panel = raw.loc[raw.InvalidFlag.eq(False)].copy()
    if len(panel) != 284 or not panel[list(OUTCOMES)].apply(lambda v: v.between(1, 7)).all().all():
        raise ValueError("Numeric outcomes must be on the archived 1–7 scale for all 284 retained respondents")
    for column, levels in ORDINAL.items():
        panel[column] = panel[column].map(dict(zip(levels, range(len(levels)))))
    if panel[[*ORDINAL, *ORIENTATIONS]].isna().any().any():
        raise ValueError("Unexpected missing scale or control value in Validation Test 2")
    summary = []
    diagnostics = []
    for group, sample, prior_scale in (
        ("as_coded", panel, 1),
        ("played_last_month", panel.loc[panel.LastPlayRecency.ge(2)], 1),
        ("as_coded_double_prior", panel, 2),
        ("as_coded_without_spending", panel, 1),
    ):
        orientation = sample[ORIENTATIONS]
        control = sample[list(ORDINAL)].astype(float)
        if group == "as_coded_without_spending":
            control = control.drop(columns="MonthlySpendingLevel")
        continuous = (orientation-orientation.mean()) / orientation.std(ddof=0)
        for coding, a_c in (("binary", orientation.gt(orientation.median()).astype(float)), ("continuous", continuous)):
            if prior_scale == 2 and coding != "binary":
                continue
            for adjusted in (False, True):
                if group != "as_coded" and not adjusted:
                    continue
                names = ["Intercept", "Agentic", "Communal", *(control if adjusted else [])]
                design = np.column_stack([np.ones(len(sample)), a_c, *([control] if adjusted else [])])
                for outcome in OUTCOMES:
                    if group == "as_coded_without_spending" and outcome != "PurchaseIntention":
                        continue
                    values = sample[outcome].to_numpy(float)
                    key = f"{group}_{coding}_{'adjusted' if adjusted else 'unadjusted'}_{outcome}"
                    beta, sigma, expectation = posterior_draws(design, values, 20261128+len(diagnostics), prior_scale=prior_scale)
                    coarse = posterior_draws(design, values, 99, grid_size=1601, prior_scale=prior_scale)[2]
                    if abs(expectation - coarse) > .0001:
                        raise ValueError(f"Residual-scale integration changed at coarser grid for {key}")
                    direction = 1 if outcome == OUTCOMES[0] else -1
                    contrast = direction * (beta[..., 1]-beta[..., 2])
                    variables = {**dict(zip(names, beta.transpose(2, 0, 1))), "Residual SD": sigma, "Predicted ordering": contrast}
                    stats = az.summary(az.from_dict(posterior=variables), hdi_prob=.95, round_to=6)
                    diagnostics.append(dict(model=key, n=len(sample), prior_scale=prior_scale, max_rhat=float(stats.r_hat.max()),
                                            min_bulk_ess=float(stats.ess_bulk.min()), min_tail_ess=float(stats.ess_tail.min()),
                                            independent_batches=4, draws_per_batch=3000, grid_expectation_difference=abs(expectation-coarse)))
                    for name, array in variables.items():
                        lower, upper = np.quantile(array, [.025, .975])
                        summary.append(dict(model=key, sample=group, n=len(sample), outcome=outcome, coding=coding, adjusted=adjusted,
                                            parameter=name, mean=np.mean(array), posterior_sd=np.std(array),
                                            lower95=lower, upper95=upper, prob_positive=np.mean(array>0)))
    table = output / "round3" / "Round3_Validation2_intentions.csv"
    pd.DataFrame(summary).to_csv(table, index=False)

    pd.DataFrame(diagnostics).to_csv(output / 'round3' / 'intention_diagnostics.csv',index=False)
