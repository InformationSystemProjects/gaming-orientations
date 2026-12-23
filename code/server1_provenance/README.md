# Server 1 measurement

process-v3.py preserves upstream rule mining and occurrence counting. For a focal action, a direct occurrence receives unit weight and each matched sequence contributes its confidence. Raw sequence extracts and SPMF are required upstream. The rule group is retained by support. See field_rules.csv in the shared data for the five field groups. The separate survey dictionary rules.xlsx replays the recalled episodes.

calendar_scores.py is the scoring stage and is called by tasks/verify.py. Build a calendar from the sampled player and date keys. Project counts of zero on a date absent from the rule table. Compute the arithmetic mean of seven daily projections from t-7 to t-1. Split each orientation strictly above its own reference mean. The main estimation sample supplies its means. Forecasts freeze the January 17–27 means. The field PCA is estimated on all 2011 rule days before splitting. No current-day match is required.

From the `code/` directory, with DATA pointing to the data subdirectory, the following commands write new files only. Do not commit their player-level output.

    python server1_provenance/calendar_scores.py DATA/panel.csv DATA/rule_days.csv DATA/main_check.csv --projection DATA/projection.csv
    python server1_provenance/calendar_scores.py DATA/forecast.csv DATA/rule_days.csv DATA/forecast_check.csv --projection DATA/projection.csv --through 2011-01-27

On the original server, replacing rule_days.csv with the complete user_day_rule_counts.csv and omitting --projection fits the full basis before subsetting. The release includes the full-log correlation matrix and projection to avoid distributing the full rule log. The stored projection and correlation are based on 4,846,164 rule days. session_counts.csv supplies the five descriptive baselines from the historical rules summary. The 10,000,000 placeholder used to rank a self-pair is never used as empirical support.

For the optional historical fatigue extraction in feature_extraction.py, set FATIGUE_DIR to the folder containing data1.txt and pro/d2. The default is a local folder named fatigue. Replication from the cleaned panel does not require these files.
