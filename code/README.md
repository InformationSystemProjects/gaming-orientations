# Replication guide

[Online Appendix (PDF)](../appendix.pdf) · [Table and figure guide](maps/TABLE_TO_TASK.csv) · [Methods](docs/METHODS.md)

## Browse the results

Open [the exhibit guide](dashboard.html) in a local browser to find the programs and output files for each analysis. The Windows and macOS launchers in [dashboard](dashboard/) also link to the input files when a data directory is configured.

## Setup

All commands below run from the `code/` folder. From the repository root, first run `cd code`. Use Python 3.13 and keep the separate data directory outside the repository. Supply the path to the folder containing `panel.csv` or its parent.

On Windows, run

    py -3.13 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe reproduce.py setup "PATH\TO\DATA_DIRECTORY"
    .venv\Scripts\python.exe reproduce.py verify

On macOS, run

    bash setup_local.sh "/path/to/data_directory"

Setup saves the data location locally in the ignored file `.data_path`. You can also set `GAMING_DATA` for a single session. Verification checks the input hashes, sample definitions, estimates and interval fields. It reads the saved results. To refit the models, follow the instructions below.

## Reproduce the analyses

With the Python environment active, run

    python reproduce.py all

This command runs the analysis groups in order and verifies the results in `output/2026/`. The [exhibit guide](dashboard.html) gives the command for each table. For a single posterior refit, use `python tasks/estimate.py main_play`.

The following checks use the supplied data or, where indicated, additional restricted inputs.

- **A4a** compares support and confidence weights in the 2011 models. Run `python reproduce.py support_weights` for the seven support-weighted contrasts. The daily match counts stay in the restricted data directory.
- **A7f** uses the five rows of aggregate [training-period parameters](maps/training_projection.csv). Set `GAMING_DAILY_LOG` to the full daily CSV to estimate those parameters again and check them against the supplied values.

See the [input descriptions and model schedules](docs/METHODS.md#supplementary-analyses). All restricted files stay outside the repository. The saved diagnostics can also be rebuilt without access to individual records by running `python tasks/diagnostics.py`.

## Check the manuscript files

If you have the manuscript sources, you can run the optional document check with

    python reviewer_audit.py "/path/to/manuscript"

The check uses the configured data directory to refit the two avatar-gender interactions reported in Table A16 and the response. It reads `main.tex`, `appendix.tex` and `response.tex` from the supplied directory and compares the reported estimates and intervals with the saved results. See [sample sizes](output/2026/sample_sizes.csv) and [descriptive statistics](output/2026/variables.csv) for Tables A2 and A2a, and [model-free correlations and confidence intervals](output/2026/observed.csv) and [comparisons by play context](output/2026/observed_by_mode.csv) for Section 4.4 and Tables A1 and A17. Table A0a summarizes the study design. Table 1 reports the [component weights](output/2026/theory_loadings.csv). Tables A13a and A13b summarize prior measures and the mapping of gaming motives to agency and communion. The two plot files are in [output/2026](output/2026/).

For Table A6, [daily team play](docs/METHODS.md#table-a6--daily-team-play-in-2018) uses the largest team in a round on the focal day. The [sample counts](output/2026/mode2018.csv) distinguish days with a recorded team, days with other recorded rounds and days without round records.

## Scope

See [methods](docs/METHODS.md) and [Server 1](server1_provenance/README.md). Replication starts with the cleaned panel and input measurement summaries. The original database linkage, fielded questionnaires, prior submissions and conceptual illustrations require historical materials. Table A2 reports [player and player-day counts](output/2026/sample_sizes.csv) for the 2011 sampling frame, the main and prediction samples, and the 2018 cohort. The two 2011 samples share 1,173 players. Verification checks avatar gender and log tenure across the two files. The [Table A16 estimates](output/2026/checks/avatar.csv) report the Communal slopes for female and male avatars and their difference (male minus female). Validation Test 1 starts with 414 retained episodes in VT1.csv. The original 433 submissions and the platform screening history are outside this package. Validation Test 2 uses the archived screening flag in VT2.csv. The translated screening question is included in the item dictionary. The field dictionary supplies the rules for Table A9 and the [survey rule comparison](output/2026/round3/rule_comparison.csv).

### Upstream checks

The standard verification also rebuilds the level control from daily levels in panel.csv. With additional restricted extracts, [the upstream checks](tasks/upstream.py) reproduce the 10,000-player sample, play days and recent group exposure. Supply any subset of the optional arguments. The script compares values in memory and writes no individual records.

    python tasks/upstream.py DATA/panel.csv --frame FRAME.csv --daily DAILY.csv --party PARTY.csv

- The 2011 frame contains 172,094 character IDs. For each account, the earliest-created character had to appear in both the daily play and purchase panel and the daily sequence-based score records. Players with no purchases were eligible. The first 10,000 entries of a seeded permutation of the sorted string keys form the sample. The frame precedes the draw. Original account linkage and exclusions are outside the replication inputs.
- The daily extract contains characterid, date, played_original, login_observed, Logout, the nine activity columns listed in the script and either daily_fatigue_used or the archived spent_gt600 flag. The current play-day check uses daily consumption strictly above 600 or the corresponding stored flag.
- The party extract supplies characterid, date and pve_party_size_sum_7d. Group exposure is the logarithm of one plus that seven-day sum.

### 2018 scoring

The standard run starts with cohort2018.csv for 1,170 matched players. For the prediction comparisons, transfer_basis.csv supplies the 2011 training scores and transfer2018.csv supplies the two 2018 principal components. The separate robustness check reads all nine actions from the restricted raw_counts.csv and writes only summary measures to output/2026/prediction/raw_counts.csv. With access to the restricted 2018 session export, the following check starts at the encoded sessions and verifies both scores and both classification columns.

    python tasks/score2018.py DATA SESSIONS.csv.gz

The session file contains characterid, day and a space-delimited actions_str for each session. It includes the week before the first outcome day. We apply the 2011 field rules and projection. Each focal action counts once, and each nonoverlapping adjacent match of one of the nine rules adds its confidence. We drop the fractional part of each daily total before constructing seven-day histories. Table A6 uses cohort means. Table A8 applies the 2011 coefficients and cutoffs to the 2018 cohort. Both models control for the preceding seven days of logins and purchase transaction counts. See [reconstruction and checks](docs/METHODS.md#table-a6--daily-team-play-in-2018).

To verify the benchmark as well, add `--all-rules RULES.csv` with the restricted 2011 dictionary for all nine action groups (antecedent, consequent, sup, conf). This applies the same adjacent matching to all nine groups. For the benchmark the seven-day totals retain fractional weights, as in the 2011 training data. The means, scales and component weights come from the training days alone.
