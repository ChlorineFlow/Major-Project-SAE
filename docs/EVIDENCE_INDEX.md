# Evidence index
Every table and figure in the paper comes from a script in scripts/, is saved under reports/, and is listed here. Logs record the git commit that produced them.

| Evidence | Script | Output | Shows |
|---|---|---|---|
| Load and schema audit | scripts/01_load_check.py | reports/audit/01_load_check.txt | files, 32 columns, dtypes, no missing values, counts equal documentation |
| Spacing, windows, splits | scripts/02_spacing_windows_check.py | reports/audit/02_spacing_windows_check.txt | 5-minute grid, window and positive counts, no patient in two splits |
