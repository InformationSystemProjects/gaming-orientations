# Validation studies

[VT1 items](VT1_fielded_items.csv) and [VT2 items](VT2_fielded_items.csv) document the fielded questions. Table A12 reports the corresponding English items. The repository contains the questionnaires and aggregate results. Individual responses remain in the restricted data directory.

VT1.csv contains 414 retained episodes, of which 244 carry the survey’s MMORPG classification. UserId links each episode to the corresponding row in VT1_play_partner.csv. gmcmc2026/surveyProcess.py maps actions to tokens. tasks/validation1_rule_support.py checks the survey dictionary and recalculates same-trait correlations with the field dictionary. experts.json supplies aggregate classifications by 21 experts.

VT2.csv contains the six orientation items, outcome and control measures and the recorded exclusion flag. The archived coding marks 133 of 417 records invalid. Of 284 retained respondents, 256 reported playing during the preceding month. The scripts use the recorded flag to select the analysis sample.
