# Validation studies

[VT1 items](VT1_fielded_items.csv) and [VT2 items](VT2_fielded_items.csv) document the fielded questions. Table A12 reports the corresponding English items. The study inputs are in the shared data folder.

VT1.csv includes 414 retained recalled episodes (244 MMORPG). UserId is a local row key. The 19 rejected records are unavailable. gmcmc2026/surveyProcess.py maps actions to tokens. tasks/validation1_rule_support.py checks the survey dictionary and recalculates same-trait correlations with the field dictionary. experts.json supplies aggregate classifications by 21 experts.

VT2.csv contains the six orientation items, outcome and control measures and the recorded exclusion flag. The archived coding marks 133 of 417 records invalid. Of 284 retained respondents, 256 reported playing during the preceding month. The original platform checks cannot be reconstructed from the flags alone.
