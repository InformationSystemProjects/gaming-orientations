"""Table A4a. Replace confidence by support within each group of nine rules."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd

from locations import inputs
from estimate import read, fit, out
from server1_provenance.calendar_scores import ACTIONS, KEY, PC, BI, fit_projection, score

ROOT = Path(__file__).resolve().parents[1]
BASIS = ROOT/'maps/support_projection.csv'
SOURCE = 'support_matches.csv.gz'
RESULT = out.parent/'checks/support_weights.csv'
MODELS = ('main_play', 'main_buy', 'mod_buy', 'main_convert', 'main_amount',
          'mod_convert', 'mod_amount')


def weights():
    rules = read('field_rules')
    for action in ACTIONS:
        group = rules.loc[rules.consequent == action].nlargest(10, 'sup')
        group = group.loc[group.antecedent != action]
        columns = [s.replace(',', '__') + '__' + action for s in group.antecedent]
        assert len(set(columns)) == len(group) == 9
        yield action, columns, group.sup.to_numpy('int64'), group.conf.to_numpy()


def counts(raw):
    support, confidence = raw[KEY].copy(), raw[KEY].copy()
    for action, columns, freq, conf in weights():
        direct = raw['direct__' + action].to_numpy('int64')
        hits = raw[columns].to_numpy('int64')
        assert (direct >= 0).all() and (hits >= 0).all() and (hits <= direct[:, None]).all()
        # Truncate once per day. The direct count has unit weight and is outside the denominator.
        support[action] = direct + (hits @ freq) // freq.sum()
        confidence[action] = np.floor(direct + hits @ conf).astype('int64')
    return support, confidence


def prepare(export):
    """On the secure server only. Save counts for the estimation sample and the full-log PCA basis."""
    players = set(read('panel').characterid)
    full, retained = [], []
    for raw in pd.read_csv(export, dtype={'characterid': str}, chunksize=125000):
        raw.rename(columns={'day': 'date'}, inplace=True)
        support, _ = counts(raw)
        np.testing.assert_array_equal(support[ACTIONS], raw[ACTIONS])
        full.append(support[ACTIONS].astype('int32'))
        retained.append(raw.loc[raw.characterid.isin(players)].drop(columns=ACTIONS))
    all_days = pd.concat(full, ignore_index=True)
    assert len(all_days) == 4846164
    matches = pd.concat(retained, ignore_index=True).sort_values(KEY)
    history = read('rule_days')
    keys = history.loc[history.characterid.isin(players), KEY]
    matches = keys.merge(matches, on=KEY, validate='one_to_one').sort_values(KEY)
    assert len(matches) == len(keys)
    fit_projection(all_days).to_csv(BASIS)
    matches.to_csv(inputs/SOURCE, index=False, compression={'method': 'gzip', 'mtime': 0})


def panel_with_support():
    panel = read('panel')
    raw = pd.read_csv(inputs/SOURCE, dtype={'characterid': str})
    support, original = counts(raw)
    benchmark = read('rule_days')
    benchmark = benchmark.loc[benchmark.characterid.isin(panel.characterid)]
    pd.testing.assert_frame_equal(original.sort_values(KEY).reset_index(drop=True),
                                  benchmark[KEY + ACTIONS].sort_values(KEY).reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    projection = pd.read_csv(BASIS, index_col=0, float_precision='round_trip')
    revised = score(panel, support, projection)
    panel[PC + BI] = revised[PC + BI]
    return panel


def summarize(name, frame):
    term = 'interaction' if name.startswith('mod_') else 'contrast'
    row = frame.loc[frame.term == term].iloc[0]
    assert row.model == name and row.chains == 4
    result = row[['model', 'term', 'n', 'players', 'estimate', 'lo', 'hi', 'rhat', 'ess',
                  'chains', 'draws']].to_dict()
    result.update(max_rhat=frame.rhat.max(), min_bulk_ess=frame.ess.min())
    return result


def refit(name, panel):
    return summarize(name, fit(name, panel))


def run():
    panel = panel_with_support()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(refit, MODELS, [panel] * len(MODELS)))
    pd.DataFrame(rows).to_csv(RESULT, index=False)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--prepare':
        prepare(sys.argv[2])
    elif len(sys.argv) == 1:
        run()
    else:
        raise SystemExit('Optional secure-server step: --prepare PATH_TO_DAILY_EXPORT')
