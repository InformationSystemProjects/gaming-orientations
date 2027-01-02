# Server 1 inputs for the field analyses

The review package contains code and aggregate results. Player records, survey responses and raw sessions stay on the restricted system. Replication from the prepared inputs starts with [the main guide](../README.md).

## Starting from the restricted database

From the code directory, use a fresh private SOURCE directory and a working copy of INPUTS containing panel.csv and forecast.csv. This entry point requires pyodbc, a locally configured read-only SQL Server data source, Java and SPMF. Set GAMING_SERVER1_DSN to the local data source name. Connection details and player records stay on the authorized machine.

    python server1_provenance/process-v3.py --from-db --source SOURCE --mine PATH_TO_SPMF_JAR --confidence INPUTS

The program reads 2011 actions, identifies the characters in those records and retrieves their party sizes. It checks the daily mean party size against the panel's team-day indicator used in the [play-context comparisons](../tasks/observed.py). PvE remains a single action in sequence2.csv. The program then builds sessions, mines the rules, creates the main inputs and, with the default switch, exports the Table A4a counts. The commands below resume from existing files.

## Field sequences and confidence weights

Run [process-v3.py](process-v3.py) from the code directory on a working copy of the restricted files. The source directory holds seq_encode.csv, ordered by player, date and session, and the field rules.xlsx. The survey workbook with the same name belongs in the private replication directory. To regenerate the two source files, add the option --mine PATH_TO_SPMF_JAR to the confidence command. This step requires Java, SPMF and sequence2.csv with characterid, starttime and actiontype. It retains Login as the start of each session and omits Logout.

    python server1_provenance/process-v3.py --source SOURCE --confidence INPUTS

INPUTS must contain the private panel.csv and forecast.csv with their original player and date keys. The confidence option selects the main specification. Each target action contributes one unit per occurrence. Each nonoverlapping adjacent match of one of the nine highest-support sequences for that action contributes its confidence.

* [Measurement](../tasks/measurement.py) uses field_rules.csv and session_counts.csv. A direct count has unit weight. The placeholder used to sort it first is excluded from empirical support.
* The five daily totals are truncated after summing across sessions. [Calendar scoring](calendar_scores.py) fits projection.csv on all 4,846,164 rule days. It uses rule_days.csv for the sampled histories, treating missing calendar days as zero counts. The correlation matrix is saved in rule_correlation.csv. The mean of the preceding seven daily projections is split at the corresponding reference mean. The estimation panel supplies its own means. The forecast uses the January 17–27 training period.
* [The benchmark](build_se1_benchmark_v3.py) retains the fractional daily totals for all nine groups. It sums the previous seven calendar days available in the forecast panel starting January 17. The resulting forecast_rules.csv supplies [the PCA check](../tasks/pca.py).

## Table A4a

The default setting USE_SUPPORT_WEIGHTING = True selects the support export in the full database run and when --confidence is absent. The export preserves all 45 rule matches and five direct counts. Each sequence receives its share of support among the nine sequences in its group.

    python server1_provenance/process-v3.py --source SOURCE
    python tasks/support_weights.py --prepare SOURCE/user_day_rule_counts_support.csv.gz

Use a fresh directory for the export and set GAMING_DATA to the working copy of the private inputs. [Preparation](../tasks/support_weights.py) fits the alternative projection on the full log and retains matches for the estimation histories. The supplied inputs already include the projection and restricted matches.

## Player and day variables

[Feature extraction](feature_extraction.py) selects the sample from the 172,094 eligible character keys and constructs the play indicator, lagged level and prior group exposure. [Upstream checks](../tasks/upstream.py) compare these variables with the panel. The main verification calls the same level calculation and checks both sets of calendar scores.
