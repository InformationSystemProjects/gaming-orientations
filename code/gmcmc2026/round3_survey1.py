"""Audit cross-method associations using the original recalled-episode scores."""

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata




TASK = "round3_validation1_mtmm"
ITEMS = ["A1Strength", "A2Independence", "A3Efficiency", "C1Friendliness", "C2Helpfulness", "C3Connection"]
SCORES = ["Agentic", "Communal", "AgenticBeh", "CommunalBeh"]
BINARY = ["AgenticBiSur", "CommunalBiSur", "AgenticBi", "CommunalBi"]
ACTIONS = [f"Act{i}" for i in range(1, 11)]
PAIRS = ((0, 2), (0, 3), (1, 3), (1, 2))
PAIR_NAMES = ("Agency--Agentic", "Agency--Communal", "Communion--Communal", "Communion--Agentic")
SEED = 20261128


def correlation(x, y, axis=-1):
    xc = x - x.mean(axis=axis, keepdims=True)
    yc = y - y.mean(axis=axis, keepdims=True)
    denominator = np.sqrt((xc**2).sum(axis=axis)*(yc**2).sum(axis=axis))
    return np.divide((xc*yc).sum(axis=axis), denominator, where=denominator>0,
                     out=np.full_like(denominator, np.nan))


def tetrachoric(x, y):
    px, py, overlap = x.mean(axis=-1), y.mean(axis=-1), (x*y).mean(axis=-1)
    a, b = ndtri(px), ndtri(py)
    lo, hi = np.full_like(px, -.997), np.full_like(px, .997)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    for _ in range(28):
        mid = (lo+hi)/2
        t = mid[..., None] * (nodes+1)/2
        aa, bb = a[..., None], b[..., None]
        integrand = np.exp(-(aa**2 - 2*t*aa*bb + bb**2)/(2*(1-t**2))) / (2*np.pi*np.sqrt(1-t**2))
        expected_overlap = px*py + (integrand @ weights)*mid/2
        lo, hi = np.where(expected_overlap < overlap, mid, lo), np.where(expected_overlap >= overlap, mid, hi)
    return np.where(np.isfinite(a*b), (lo+hi)/2, np.nan)


def descriptive(panel):
    rows = []
    for group, sample in (
        ("all", panel), ("MMORPG", panel.loc[panel.IsMMORPG.eq(1)]),
        ("at_least_five_mapped_tokens", panel.loc[panel.action_count.ge(5)]),
    ):
        n = len(sample)
        sampled = np.vstack([np.arange(n), np.random.default_rng(SEED).integers(n, size=(2000, n))])
        x = sample[SCORES].to_numpy(float)[sampled]
        b = sample[BINARY].to_numpy(float)[sampled]
        r = rankdata(x, axis=1)
        statistics = {
            "Pearson": [correlation(x[:, :, j], x[:, :, k]) for j, k in PAIRS],
            "Spearman": [correlation(r[:, :, j], r[:, :, k]) for j, k in PAIRS],
            "Phi": [correlation(b[:, :, j], b[:, :, k]) for j, k in PAIRS],
            "Tetrachoric": [tetrachoric(b[:, :, j], b[:, :, k]) for j, k in PAIRS],
        }
        for method, data in statistics.items():
            for pair, values in zip((*PAIR_NAMES, "Agency gap", "Communion gap"),
                                    (*data, data[0]-data[1], data[2]-data[3])):
                lo, hi = np.nanquantile(values[1:], [.025, .975])
                rows.append(dict(group=group, method=method, pair=pair, n=n, value=values[0], lo95=lo, hi95=hi))
    return pd.DataFrame(rows)


def reliability(panel, rule_path):
    from gmcmc2026.surveyProcess import ACTION_LABEL_MAP, compute_ac_from_pca_behavior

    scored = ["AgenticBeh", "CommunalBeh"]
    full = compute_ac_from_pca_behavior(panel.drop(columns=scored), rules_path=str(rule_path))
    if not np.allclose(full[scored], panel[scored], rtol=0, atol=1e-10):
        raise ValueError("Archived rule file does not replay both full recalled-episode scores")
    eligible = panel.loc[panel.action_count.ge(5)]
    early, late = (eligible.drop(columns=scored).copy() for _ in range(2))
    early[ACTIONS], late[ACTIONS] = None, None
    for index, row in eligible[ACTIONS].iterrows():
        actions = [item for item in row if ACTION_LABEL_MAP.get(str(item).strip(), [])]
        midpoint = len(actions)//2
        early.loc[index, ACTIONS[:midpoint]] = actions[:midpoint]
        late.loc[index, ACTIONS[:len(actions)-midpoint]] = actions[midpoint:]
    halves = [compute_ac_from_pca_behavior(part, rules_path=str(rule_path)) for part in (early, late)]
    rows = []
    for i, (survey, behavior) in enumerate(zip(SCORES[:2], scored)):
        items = eligible[ITEMS[3*i:3*i+3]].astype(float)
        alpha = 1.5*(1-items.var().sum()/items.sum(axis=1).var())
        split_r = halves[0][behavior].corr(halves[1][behavior])
        sb = 2*split_r/(1+split_r) if split_r > 0 else None
        raw_r = eligible[survey].corr(eligible[behavior])
        adjusted = raw_r/np.sqrt(alpha*sb) if sb is not None and alpha > 0 else None
        rows.append(dict(trait=survey, n=len(eligible), alpha=alpha, split_r=split_r,
                         spearman_brown=sb, observed=raw_r, disattenuated=adjusted))
    return rows


def latent_mtmm(panel):
    import pymc as pm
    import pytensor.tensor as pt

    data = panel[[*ITEMS, *SCORES[2:]]].to_numpy(float)
    data = (data-data.mean(axis=0))/data.std(axis=0, ddof=0)
    scatter = data.T @ data
    with pm.Model() as model:
        survey_r = pm.Uniform("survey_trait_correlation", -.95, .95)
        survey_cov = pt.stack([pt.stack([1., survey_r]), pt.stack([survey_r, 1.])])
        loading = pm.HalfNormal("item_loading", .8, shape=6)
        zero = pt.zeros(3)
        survey = pt.stack([pt.concatenate([loading[:3], zero]), pt.concatenate([zero, loading[3:]])], axis=1)
        proxy = pm.Normal("proxy_loading", 0., .5, shape=(2, 2))
        loadings = pt.concatenate([survey, proxy], axis=0)
        item_sd = pm.HalfNormal("item_sd", 1, shape=6)
        proxy_sd = pm.HalfNormal("proxy_sd", 1, shape=2)
        proxy_r = pm.Uniform("proxy_residual_correlation", -.95, .95)
        cross = proxy_r*pt.prod(proxy_sd)
        noise = pt.diag(pt.concatenate([item_sd**2, proxy_sd**2]))
        noise = pt.set_subtensor(noise[6, 7], cross)
        noise = pt.set_subtensor(noise[7, 6], cross)
        covariance = loadings @ survey_cov @ loadings.T + noise
        chol = pt.linalg.cholesky(covariance)
        pm.Potential("likelihood", -(len(data)*pt.log(pt.diag(chol)).sum()
                                     + .5*pt.trace(pt.linalg.solve(covariance, scatter))))
        correlations = (proxy @ survey_cov).T / pt.sqrt(pt.diag(covariance)[6:])
        pm.Deterministic("cross_method_r", correlations)
        pm.Deterministic("monotrait_gap", pt.stack([correlations[0, 0]-correlations[0, 1],
                                                   correlations[1, 1]-correlations[1, 0]]))
        posterior = pm.sample(chains=4, cores=1, tune=1000, draws=3000, target_accept=.93,
                              random_seed=SEED, progressbar=False)
    stats = az.summary(posterior, hdi_prob=.95, round_to=6)
    diag = {"chains": 4, "draws_per_chain": 3000, "warmup": 1000,
            "max_rhat": float(stats.r_hat.max()), "min_bulk_ess": float(stats.ess_bulk.min()),
            "min_tail_ess": float(stats.ess_tail.min()), "divergences": int(posterior.sample_stats.diverging.sum())}
    if diag["divergences"] or diag["max_rhat"] >= 1.01 or min(diag["min_bulk_ess"], diag["min_tail_ess"]) < 400:
        raise ValueError(f"Latent MTMM did not meet sampling diagnostics: {diag}")
    values = posterior.posterior
    correlations = values.cross_method_r.values.reshape(-1, 2, 2)
    contrasts = values.monotrait_gap.values.reshape(-1, 2)
    rows = []
    for label, draws in zip((*PAIR_NAMES, "Agency gap", "Communion gap"),
                            (correlations[:, 0, 0], correlations[:, 0, 1], correlations[:, 1, 1],
                             correlations[:, 1, 0], contrasts[:, 0], contrasts[:, 1])):
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append(dict(pair=label, mean=draws.mean(), lo95=lo, hi95=hi, prob_positive=np.mean(draws>0)))
    return rows, diag


def run(config):
    (Path(config["output_root"]) / "round3").mkdir(parents=True, exist_ok=True)

    from gmcmc2026.surveyProcess import ACTION_LABEL_MAP

    root, output = (Path(config[key]) for key in ("project_root", "output_root"))
    panel = pd.read_csv(root / "data/VT1.csv",float_precision="round_trip")
    panel["action_count"] = panel[ACTIONS].apply(
        lambda column: column.map(lambda value: len(ACTION_LABEL_MAP.get(str(value).strip(), [])))
    ).sum(axis=1)
    if panel[[*ITEMS, *SCORES, *BINARY]].isna().any().any() or len(panel) != 414:
        raise ValueError("Expected 414 complete Validation Test 1 scores")
    descriptive_path = output / "round3" / "Round3_Validation1_observed.csv"
    descriptive(panel).to_csv(descriptive_path, index=False)
    reliability_rows = reliability(panel, root / "data/rules.xlsx")
    latent, diagnostics = latent_mtmm(panel)
    latent_path = output / "round3" / "Round3_Validation1_latent.csv"
    pd.DataFrame(latent).to_csv(latent_path, index=False)
    import json
    (output/"round3/VT1_checks.json").write_text(json.dumps(dict(reliability=reliability_rows,diagnostics=diagnostics),default=str))
