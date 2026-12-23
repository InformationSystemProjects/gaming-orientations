"""VT1: compare the two matching correlations to the two crossed correlations."""
from locations import inputs, repo
import numpy as np
import pandas as pd
from scipy.stats import rankdata

SCORES = ['Agentic', 'Communal', 'AgenticBeh', 'CommunalBeh']
BINARY = ['AgenticBiSur', 'CommunalBiSur', 'AgenticBi', 'CommunalBi']


def profiles(values, method):
    if method == 'Spearman':
        values = rankdata(values, method='average', axis=-2)
    centered = values - values.mean(axis=-2, keepdims=True)
    a, c, ab, cb = np.moveaxis(centered / values.std(axis=-2, keepdims=True), -1, 0)
    return a - c, ab - cb


def run():
    panel = pd.read_csv(inputs / 'VT1.csv', float_precision='round_trip')
    assert len(panel) == panel.UserId.nunique() == 414
    assert panel[SCORES + BINARY].notna().all().all()
    for score, indicator in zip(SCORES, BINARY):
        np.testing.assert_array_equal(panel[score] > panel[score].median(), panel[indicator])
    rng = np.random.default_rng(12122026)
    bootstrap = np.random.default_rng(12012)
    rows = []
    for label, d in [('All', panel), ('MMORPG', panel[panel.IsMMORPG == 1])]:
        n = len(d)
        indices = bootstrap.integers(n, size=(4000, n))
        for method in ('Phi', 'Spearman'):
            values = d[BINARY if method == 'Phi' else SCORES].to_numpy(float)
            u, v = profiles(values, method)
            # Expanding the product gives (AA + CC - AC - CA) / 2.
            gap = u @ v / (2 * n)
            draws = []
            for ix in np.array_split(indices, 20):
                a, b = profiles(values[ix], method)
                draws.extend((a * b).mean(axis=1) / 2)
            lo, hi = np.quantile(draws, [.025, .975])
            # Both episode scores move together relative to the survey pair.
            extreme = 0
            for _ in range(50):
                null = rng.permuted(np.tile(v, (1000, 1)), axis=1) @ u / (2 * n)
                extreme += np.sum(abs(null) >= abs(gap) - 1e-12)
            rows.append([label, n, method, gap, lo, hi, (extreme + 1) / 50001])
    table = pd.DataFrame(rows, columns='sample n method estimate lo hi p_two_sided'.split())
    target = repo / 'output/2026/round3/VT1_average_gap.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    print(table.round(5).to_string(index=False))


if __name__ == '__main__':
    run()
