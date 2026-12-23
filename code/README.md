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

Setup saves the data location locally in the ignored file `.data_path`. You can also set `GAMING_DATA` for a single session. The verification step checks the input hashes.

## Reproduce the analyses

With the Python environment active, run

    python reproduce.py all

This command regenerates the results in `output/2026/` and runs the verification checks. To run a single group, replace `all` with `estimates`, `checks`, `selection`, `prediction`, `survey` or `verify`. Run `estimates` before `checks`. For a single posterior refit, use `python tasks/estimate.py main_play`. Scripts in `exhibits/` verify saved results by default and refit the corresponding group with `--refit`.

## Check the manuscript files

If you have the manuscript sources, you can run the optional document check with

    python reviewer_audit.py "/path/to/manuscript"

The check reads `main.tex`, `appendix.tex` and `response.tex` from the supplied directory and compares the reported estimates and intervals with the saved results. See [sample sizes](output/2026/sample_sizes.csv) and [descriptive statistics](output/2026/variables.csv) for Tables A2 and A2a, and [model-free correlations and confidence intervals](output/2026/observed.csv) for Section 4.4 and Table A17. Tables 1, 2 and A13a summarize theory, study design and prior research. The two plot files are in [output/2026](output/2026/).

For Table A6, [daily team play](docs/METHODS.md#table-a6--daily-team-play-in-2018) uses the largest team in a round on the focal day. The [sample counts](output/2026/mode2018.csv) distinguish days with a recorded team, days with other recorded rounds and days without round records.

## Scope

See [methods](docs/METHODS.md) and [Server 1](server1_provenance/README.md). Replication starts with the cleaned panel and input measurement summaries. Table A2 source-log totals, original database exclusions, fielded questionnaires, prior submissions and conceptual illustrations require historical materials. See [sample counts](output/2026/sample_sizes.csv) for the analysis panel, forecasts and later cohort. The 20,000-player forecast sample shares 1,173 players with the main panel. Its validation split is by date. The survey dictionary reproduces the original recalled episodes. The field dictionary supplies the rules for Table A9 and the survey sensitivity in Table A23.
