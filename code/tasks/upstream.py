"""Check the analysis sample and measured controls without writing player records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server1_provenance.feature_extraction import (
    KEY, group_exposure, play_day, previous_level, select_ids,
)


def check_level(panel):
    z = previous_level(panel)
    np.testing.assert_allclose(z, panel.progression_level_z, atol=2e-6, rtol=0)
    np.testing.assert_allclose(z**2, panel.progression_level_z2, atol=2e-6, rtol=0)


def table(path, columns=None):
    if path.suffix == ".parquet":
        t = pd.read_parquet(path, columns=columns).reset_index(drop=True)
    else:
        t = pd.read_csv(path, dtype={"characterid": str}, usecols=columns)
    t["characterid"] = t.characterid.astype(str)
    if "date" in t:
        t["date"] = pd.to_datetime(t.date).dt.normalize()
    return t


def align(panel, daily):
    return daily.set_index(KEY).loc[pd.MultiIndex.from_frame(panel[KEY])].reset_index()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--frame", type=Path)
    p.add_argument("--daily", type=Path)
    p.add_argument("--party", type=Path)
    args = p.parse_args()
    panel = table(args.panel)
    check_level(panel)
    print("Validated lagged level and its square on", len(panel), "player-days")
    if args.frame:
        frame = table(args.frame, ["characterid"])
        assert not frame.characterid.isna().any()
        assert set(select_ids(frame.characterid)) == set(panel.characterid)
        print("Reproduced all 10,000 sampled keys")
    if args.daily:
        days = align(panel, table(args.daily))
        np.testing.assert_array_equal(play_day(days), panel.played)
        print("Validated", int(panel.played.sum()), "play days")
    if args.party:
        party = align(panel, table(args.party, KEY + ["pve_party_size_sum_7d"]))
        np.testing.assert_allclose(group_exposure(party), panel.network_group_exposure_7d,
                                   atol=2e-6, rtol=0)
        print("Validated group exposure on", len(party), "player-days")
